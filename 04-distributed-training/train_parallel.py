"""
train_parallel.py - "모델 자체를 여러 GPU 로 쪼개는" native PyTorch 병렬화 예제 (Tensor / Pipeline Parallel)

train_native.py 의 DDP / FSDP / DeepSpeed 는 모두 "데이터 병렬(Data Parallel)" 계열입니다.
  - 각 GPU 가 서로 다른 데이터를 받아서, 레이어 하나를 "통째로" 계산합니다.
  - FSDP / ZeRO-3 도 가중치를 나눠서 "보관"할 뿐, 계산 직전에 all-gather 로 다시 모아서 계산합니다.

이 스크립트는 "계산 자체"를 나누는 모델 병렬(Model Parallel) 두 가지를 보여줍니다. (--strategy)

  ┌────────┬──────────────────────────────────────────────────────────────────────────────┐
  │ tp     │ Tensor Parallel (torch.distributed.tensor.parallel)  +  FSDP2 (2D 병렬)      │
  │        │  - 레이어 안의 "행렬곱"을 GPU 들이 나눠서 계산 (Megatron-LM 방식)             │
  │        │      Attention : q/k/v = 열(column) 분할 -> 헤드를 GPU 마다 나눠 가짐        │
  │        │                  proj  = 행(row) 분할    -> 결과를 all-reduce 로 합침        │
  │        │      MLP       : fc    = 열 분할 -> GELU(각자) -> proj = 행 분할 + all-reduce │
  │        │  - 블록마다 forward 2회 + backward 2회 all-reduce -> 통신이 매우 잦음         │
  │        │    => 반드시 "노드 안"(빠른 GPU 간 연결)에서만 사용. 노드 사이는 FSDP 로 나눔 │
  │        │  - DeviceMesh (dp, tp) = (노드 수, 노드당 GPU 수) 2차원 mesh                 │
  ├────────┼──────────────────────────────────────────────────────────────────────────────┤
  │ pp     │ Pipeline Parallel (torch.distributed.pipelining)  +  데이터 병렬              │
  │        │  - 레이어를 "층 단위로" 잘라 GPU(그룹)마다 다른 층을 맡김                    │
  │        │      stage 0 (노드 0): 임베딩 + 블록 0~17                                    │
  │        │      stage 1 (노드 1): 블록 18~35 + ln_f + lm_head + loss                    │
  │        │  - 배치를 micro-batch 로 쪼개서 컨베이어 벨트처럼 흘려보냄 (1F1B / GPipe)     │
  │        │  - stage 사이에는 activation 만 주고받음 (P2P send/recv) -> 통신량이 작음     │
  │        │    => 느린 네트워크로 연결된 "노드 사이"에 적합                              │
  │        │  - DeviceMesh (pp, dp) = (노드 수, 노드당 GPU 수): 노드 안 4장은 데이터 병렬  │
  └────────┴──────────────────────────────────────────────────────────────────────────────┘

2노드 x 4GPU(=8) 에서의 GPU 배치 (rank 번호는 torchrun 이 노드 순서대로 부여: 노드0=0~3, 노드1=4~7)

  tp:  mesh (dp=2, tp=4)                     pp:  mesh (pp=2, dp=4)
       노드0 [0 1 2 3] <- TP 그룹 (블록을 4조각)     노드0 [0 1 2 3] <- stage 0 (4장이 데이터 병렬)
       노드1 [4 5 6 7] <- TP 그룹                    노드1 [4 5 6 7] <- stage 1
         ↕ FSDP(dp) 로 노드 간 샤딩                    ↕ activation 을 P2P 로 전달 (0->4, 1->5, ...)

실행 예)
  sbatch train_parallel.sbatch --strategy tp
  sbatch train_parallel.sbatch --strategy pp --pp-schedule 1f1b

CPU 스모크 테스트 (gloo, 4 프로세스)
  torchrun --nproc-per-node=4 train_parallel.py --strategy tp --tp-size 2 --n-layer 2 --n-embd 128 --n-head 4 ...
"""

import argparse
import json
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.utils.data import DataLoader, DistributedSampler

from data import TokenBinDataset
from model import GPT, MODEL_PRESETS, CausalSelfAttention, GPTConfig, estimate_flops_per_token, gpu_peak_flops

# train_native.py 의 공통 유틸 재사용 (분산 초기화, rank0 출력, LR 스케줄, weight decay 그룹)
from train_native import build_param_groups, cosine_lr, log0, setup_distributed


# ---------------------------------------------------------------------------
# 인자 파싱
# ---------------------------------------------------------------------------
# 전략별 기본 배치. 모두 train_native.py 와 같은 global batch(128 시퀀스 = 131,072 토큰/step)가 되도록 맞춤
#   global 시퀀스 수 = batch_size x grad_accum x dp_size
#   tp: dp=2 (노드 수) -> 4 x 16 x 2 = 128
#   pp: dp=4 (노드당 GPU) -> 32 x 1 x 4 = 128   (32 시퀀스를 micro-batch 16개(각 2 시퀀스)로 쪼갬)
STRATEGY_DEFAULTS = {
    "tp": dict(batch_size=4, grad_accum=16),
    "pp": dict(batch_size=32, grad_accum=1),
}


def parse_args():
    p = argparse.ArgumentParser(description="GPT-2 pre-training with Tensor / Pipeline Parallel (native PyTorch)")
    p.add_argument("--strategy", choices=["tp", "pp"], required=True)
    # 병렬 크기 (기본값: tp = 노드당 GPU 수, pp = 노드 수 -> 위 docstring 의 배치)
    p.add_argument("--tp-size", type=int, default=None, help="TP 그룹 크기 (기본: 노드당 GPU 수)")
    p.add_argument("--pp-size", type=int, default=None, help="pipeline stage 수 (기본: 노드 수)")
    p.add_argument("--n-microbatches", type=int, default=16, help="pp: 한 번의 schedule.step 을 몇 조각으로 나눌지")
    p.add_argument("--pp-schedule", choices=["1f1b", "gpipe"], default="1f1b")
    # 데이터 / 출력
    p.add_argument("--data-dir", default="/shared/data/wikitext103")
    p.add_argument("--out-dir", default="/shared/outputs/gpt2-parallel")
    # 모델 (train_native.py 와 동일)
    p.add_argument("--model-size", choices=list(MODEL_PRESETS), default="large")
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--seq-len", type=int, default=1024)
    # 배치: None 이면 STRATEGY_DEFAULTS 사용
    p.add_argument("--batch-size", type=int, default=None, help="데이터 병렬 replica 1개당 batch (시퀀스 수)")
    p.add_argument("--grad-accum", type=int, default=None)
    # 옵티마이저 / 스케줄 / 로깅
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--eval-iters", type=int, default=20, help="평가에 사용할 배치 수 (데이터 병렬 replica 당)")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    L, H, E = MODEL_PRESETS[args.model_size]
    args.n_layer = args.n_layer or L
    args.n_head = args.n_head or H
    args.n_embd = args.n_embd or E
    for k, v in STRATEGY_DEFAULTS[args.strategy].items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


# ---------------------------------------------------------------------------
# 공통: gradient norm 계산 + clipping (여러 종류의 샤딩이 섞여 있어도 동작하도록 직접 구현)
# ---------------------------------------------------------------------------
def clip_grad_norm(params, max_norm: float, world_size: int, group=None, n_copies: int = 1):
    """전체 모델의 gradient L2 norm 을 구해 max_norm 으로 clipping 하고 norm 을 반환.

    torch.nn.utils.clip_grad_norm_ 은 모든 DTensor 가 "같은 mesh" 에 있어야 합니다.
    tp 전략에서는 블록 Linear 는 (dp, tp) 2D mesh, 임베딩/LayerNorm 은 dp 1D mesh 라서 섞여 있으므로
    "각 rank 가 가진 조각의 제곱합"을 모아서 직접 계산합니다.

    - DTensor: Shard 된 mesh 차원 수만큼 서로 다른 조각이 있고, 나머지(Replicate)는 같은 값의 복제본.
               -> 전체 world 에서 같은 조각이 (world / 조각 수) 번 중복되므로 그만큼 나눠서 더함
    - 일반 텐서(pp): 같은 stage 의 dp rank 들이 같은 값을 가짐 -> n_copies(=dp) 로 나눔
    """
    from torch.distributed.tensor import DTensor

    params = [p for p in params if p.grad is not None]
    device = params[0].grad.device
    total = torch.zeros((), device=device, dtype=torch.float32)
    for p in params:
        g = p.grad
        if isinstance(g, DTensor):
            n_shards = 1
            for i, pl in enumerate(g.placements):
                if pl.is_shard():
                    n_shards *= g.device_mesh.size(i)
            total += g.to_local().float().pow(2).sum() * (n_shards / world_size)
        else:
            total += g.float().pow(2).sum() / n_copies
    dist.all_reduce(total, op=dist.ReduceOp.SUM, group=group)
    norm = total.sqrt()
    scale = (max_norm / (norm + 1e-6)).clamp(max=1.0)
    for p in params:
        p.grad.mul_(scale)
    return norm


# =============================================================================
# 1) Tensor Parallel (+ FSDP2 = 2D 병렬)
# =============================================================================
class TPAttention(nn.Module):
    """Tensor Parallel 용 attention.

    model.py 의 CausalSelfAttention 은 Q/K/V 를 한 번에 계산하는 qkv Linear(출력 3C) 하나를 씁니다.
    이것을 그대로 열 분할하면 GPU0 은 [Q 전체 + K 일부], GPU1 은 [K 나머지 + V 일부] ... 처럼
    헤드 경계와 맞지 않게 잘립니다. 그래서 q / k / v 3개 Linear 로 분리한 뒤 각각 열 분할합니다.
      -> GPU 마다 "n_head / tp 개의 헤드"를 온전히 가지게 되고, attention 계산은 통신 없이 각자 수행
    가중치는 원래 qkv 에서 그대로 복사하므로 수학적으로 같은 모델입니다.
    """

    def __init__(self, attn: CausalSelfAttention):
        super().__init__()
        C = attn.n_embd
        self.head_dim = C // attn.n_head
        self.dropout = attn.dropout
        self.q = nn.Linear(C, C, bias=False)
        self.k = nn.Linear(C, C, bias=False)
        self.v = nn.Linear(C, C, bias=False)
        with torch.no_grad():
            wq, wk, wv = attn.qkv.weight.split(C, dim=0)  # qkv.weight: (3C, C) = [Wq; Wk; Wv]
            self.q.weight.copy_(wq)
            self.k.weight.copy_(wk)
            self.v.weight.copy_(wv)
        self.proj = attn.proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        # ColwiseParallel 적용 후에는 q/k/v 출력이 (B, T, C/tp) 인 "로컬" 텐서입니다.
        # 그래서 헤드 수를 고정값(n_head) 대신 -1 로 두어 "이 GPU 가 맡은 헤드 수(n_head/tp)" 가 되게 합니다.
        q = self.q(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        k = self.k(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, -1, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(B, T, -1)  # (B, T, C/tp)
        # RowwiseParallel: 각 GPU 가 부분 합(partial sum)을 계산 -> all-reduce 로 합쳐 (B, T, C) 복원
        return self.proj(y)


def build_tp(model: GPT, device, args):
    """2D mesh (dp, tp) 를 만들고, 블록에 TP 를 적용한 뒤 dp 차원으로 FSDP2 샤딩."""
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

    world = dist.get_world_size()
    tp = args.tp_size or int(os.environ.get("LOCAL_WORLD_SIZE", world))
    assert world % tp == 0, f"world_size {world} 는 tp_size {tp} 로 나누어 떨어져야 합니다"
    assert args.n_head % tp == 0, f"n_head {args.n_head} 는 tp_size {tp} 로 나누어 떨어져야 합니다 (헤드 단위 분할)"
    dp = world // tp
    # mesh 의 마지막 차원(tp)이 "연속된 rank" = 같은 노드 안의 GPU 들이 됩니다 (rank = dp_idx * tp + tp_idx)
    mesh = init_device_mesh(device.type, (dp, tp), mesh_dim_names=("dp", "tp"))
    log0(f"[tp] device mesh (dp={dp}, tp={tp}):\n{mesh.mesh.tolist()}")

    # 모든 rank 가 같은 seed 로 "전체 모델"을 만든 상태 -> 디바이스로 옮긴 뒤 TP 로 잘라냄
    #   (parallelize_module 은 각 rank 의 전체 텐서에서 자기 조각만 남김. 774M fp32 = 3GB 라 GPU 에 잠깐 올려도 OK)
    model.to(device)
    for block in model.blocks:
        block.attn = TPAttention(block.attn)
        parallelize_module(
            block,
            mesh["tp"],
            {
                # Colwise: weight 를 출력 차원으로 분할. 입력은 모든 GPU 에 동일(Replicate)
                #          backward 에서 입력 gradient 를 all-reduce
                "attn.q": ColwiseParallel(),
                "attn.k": ColwiseParallel(),
                "attn.v": ColwiseParallel(),
                # Rowwise: weight 를 입력 차원으로 분할. 출력은 partial sum -> forward 에서 all-reduce
                "attn.proj": RowwiseParallel(),
                "mlp.fc": ColwiseParallel(),
                "mlp.proj": RowwiseParallel(),
            },
        )
        # LayerNorm(ln1, ln2) 은 분할하지 않음: 입력이 TP 그룹 안에서 같으므로 gradient 도 같게 나옴
    # 임베딩 / ln_f / lm_head(=wte 공유) 도 TP 로 나누지 않고 그대로 둠 (전체 774M 중 ~66M)
    #   -> 어휘(vocab) 방향 분할 + loss_parallel 까지 하면 더 절약되지만 예제를 단순하게 유지

    # 노드 간(dp 차원)은 FSDP2 로 샤딩. TP 로 잘린 DTensor 를 dp 방향으로 한 번 더 샤딩 => 2D (dp x tp)
    #   블록 Linear 는 GPU 1장당 1/(dp*tp) = 1/8, 임베딩 등은 1/dp = 1/2 만 보관
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        fully_shard(block, mesh=mesh["dp"], mp_policy=mp)
    fully_shard(model, mesh=mesh["dp"], mp_policy=mp)

    opt = torch.optim.AdamW(build_param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    return model, opt, mesh, dp, tp


# =============================================================================
# 2) Pipeline Parallel (+ 데이터 병렬)
# =============================================================================
class GPTStage(nn.Module):
    """GPT 의 일부 층만 가진 pipeline stage.

    첫 stage  : 토큰 ID -> 임베딩 -> 블록들 -> hidden state (다음 stage 로 send)
    중간 stage: hidden -> 블록들 -> hidden
    마지막    : hidden -> 블록들 -> ln_f -> lm_head -> logits (loss 는 schedule 의 loss_fn 이 계산)

    주의) 원래 모델은 wte(입력 임베딩)와 lm_head 가 가중치를 공유(weight tying)하지만,
          두 모듈이 서로 다른 GPU(stage)에 있으므로 공유할 수 없습니다.
          -> 마지막 stage 의 lm_head 는 wte 를 "복사"해서 시작하고 이후 따로 학습됩니다 (+64M 파라미터).
             (Megatron-LM 은 두 stage 간 gradient 를 all-reduce 해서 tying 을 유지하기도 합니다)
    """

    def __init__(self, full: GPT, start: int, end: int, is_first: bool, is_last: bool):
        super().__init__()
        self.cfg = full.cfg
        self.is_first, self.is_last = is_first, is_last
        if is_first:
            self.wte, self.wpe, self.drop = full.wte, full.wpe, full.drop
        self.blocks = nn.ModuleList(full.blocks[start:end])
        if is_last:
            self.ln_f = full.ln_f
            self.lm_head = nn.Linear(full.cfg.n_embd, full.cfg.vocab_size, bias=False)
            with torch.no_grad():
                self.lm_head.weight.copy_(full.wte.weight)  # tying 해제: 복사본으로 시작

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.is_first:
            pos = torch.arange(x.size(1), device=x.device)
            x = self.drop(self.wte(x) + self.wpe(pos))
        for block in self.blocks:
            if self.cfg.activation_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if self.is_last:
            x = self.lm_head(self.ln_f(x))
        return x


def build_pp(model: GPT, device, args):
    """2D mesh (pp, dp) 를 만들고, 내 pp 위치에 해당하는 층만 남긴 stage 와 schedule 을 생성."""
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

    world = dist.get_world_size()
    local = int(os.environ.get("LOCAL_WORLD_SIZE", world))
    pp = args.pp_size or max(1, world // local)  # 기본: 노드 수
    assert world % pp == 0, f"world_size {world} 는 pp_size {pp} 로 나누어 떨어져야 합니다"
    assert args.n_layer >= pp, "블록 수가 stage 수보다 많아야 합니다"
    dp = world // pp
    # 첫 차원(pp)이 바뀌려면 rank 가 dp 만큼 건너뜀 -> 같은 노드(연속 rank)가 같은 stage
    mesh = init_device_mesh(device.type, (pp, dp), mesh_dim_names=("pp", "dp"))
    pp_rank = mesh.get_local_rank("pp")
    log0(f"[pp] device mesh (pp={pp}, dp={dp}):\n{mesh.mesh.tolist()}")

    # 블록을 stage 수로 균등 분할 (나머지는 앞 stage 부터 1개씩)
    #   참고: 마지막 stage 는 lm_head(vocab 50k) 계산이 추가로 있어 조금 더 무겁습니다.
    #         실제로는 마지막 stage 에 블록을 덜 주는 식으로 균형을 맞추기도 합니다 (실습 과제)
    per, rem = divmod(args.n_layer, pp)
    bounds, s = [], 0
    for i in range(pp):
        e = s + per + (1 if i < rem else 0)
        bounds.append((s, e))
        s = e
    start, end = bounds[pp_rank]
    stage_mod = GPTStage(model, start, end, is_first=pp_rank == 0, is_last=pp_rank == pp - 1).to(device)
    del model  # 내 stage 에 없는 층은 버림 (CPU 메모리 해제)
    n_stage = sum(p.numel() for p in stage_mod.parameters())
    print(f"[pp] rank {dist.get_rank()}: stage {pp_rank} = blocks {start}~{end - 1}"
          f"{' + embedding' if pp_rank == 0 else ''}{' + lm_head' if pp_rank == pp - 1 else ''}"
          f" ({n_stage / 1e6:.0f}M params)", flush=True)

    # PipelineStage: 앞/뒤 stage 와 P2P 로 activation(forward) / gradient(backward) 를 주고받는 래퍼
    #   group = pp 방향 프로세스 그룹 (예: rank 1 은 rank 5 와 짝)
    stage = PipelineStage(stage_mod, stage_index=pp_rank, num_stages=pp, device=device, group=mesh["pp"].get_group())

    def loss_fn(logits, target):
        # 마지막 stage 에서 micro-batch 마다 호출됨. fp32 로 계산 (수치 안정성)
        return F.cross_entropy(logits.float().view(-1, logits.size(-1)), target.view(-1))

    # 1F1B : forward 1번, backward 1번을 번갈아 실행 -> 동시에 들고 있는 activation 이 최대 pp 개 (메모리 절약)
    # GPipe: 모든 micro-batch forward 후 모든 backward -> activation 을 n_microbatches 개 모두 보관
    # scale_grads=True(기본): micro-batch 수로 gradient 를 나눠 "평균" 으로 만듦
    Schedule = Schedule1F1B if args.pp_schedule == "1f1b" else ScheduleGPipe
    schedule = Schedule(stage, n_microbatches=args.n_microbatches, loss_fn=loss_fn)

    opt = torch.optim.AdamW(build_param_groups(stage_mod, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    return stage_mod, schedule, opt, mesh, dp, pp


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    torch.manual_seed(args.seed)  # 모든 rank 가 같은 초기 가중치 -> TP/PP 가 각자 자기 조각을 잘라감
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    log0("=" * 80)
    log0(f"strategy={args.strategy}  world_size={world_size}  device={device}")
    log0(json.dumps(vars(args), indent=2))

    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    cfg = GPTConfig(
        vocab_size=meta["vocab_size_padded"],
        block_size=args.seq_len,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        activation_checkpointing=args.activation_checkpointing,
    )
    model = GPT(cfg)
    n_params = model.num_params()
    flops_per_token = estimate_flops_per_token(cfg, n_params)
    peak_flops = gpu_peak_flops(torch.cuda.get_device_name()) if device.type == "cuda" else float("nan")
    log0(f"model params: {n_params / 1e6:.1f}M  (n_layer={cfg.n_layer}, n_head={cfg.n_head}, n_embd={cfg.n_embd})")

    # ---------------- 병렬화 ----------------
    if args.strategy == "tp":
        model, opt, mesh, dp, tp = build_tp(model, device, args)
        dp_rank = mesh.get_local_rank("dp")
        params = list(model.parameters())
    else:
        model, schedule, opt, mesh, dp, pp = build_pp(model, device, args)
        dp_rank = mesh.get_local_rank("dp")
        pp_rank = mesh.get_local_rank("pp")
        is_first, is_last = pp_rank == 0, pp_rank == pp - 1
        params = list(model.parameters())
        dp_group = mesh["dp"].get_group()
        assert args.batch_size % args.n_microbatches == 0, "batch_size 는 n_microbatches 로 나누어 떨어져야 합니다"

    # ---------------- 데이터 ----------------
    # 데이터는 "데이터 병렬 차원(dp)" 으로만 나눕니다.
    #   tp: 같은 TP 그룹(노드 안 4장)은 "같은 배치"를 받아 한 레이어를 나눠 계산
    #   pp: 같은 pipeline(노드 0 의 GPU i 와 노드 1 의 GPU i)은 같은 배치를 사용 (실제로 토큰이 필요한 건 첫 stage)
    train_ds = TokenBinDataset(os.path.join(args.data_dir, "train.bin"), args.seq_len)
    val_ds = TokenBinDataset(os.path.join(args.data_dir, "val.bin"), args.seq_len)
    train_sampler = DistributedSampler(train_ds, num_replicas=dp, rank=dp_rank, shuffle=True, seed=args.seed, drop_last=True)
    val_sampler = DistributedSampler(val_ds, num_replicas=dp, rank=dp_rank, shuffle=False, drop_last=True)
    loader_kwargs = dict(batch_size=args.batch_size, num_workers=args.num_workers, drop_last=True,
                         pin_memory=device.type == "cuda", persistent_workers=args.num_workers > 0)
    train_loader = DataLoader(train_ds, sampler=train_sampler, **loader_kwargs)
    val_loader = DataLoader(val_ds, sampler=val_sampler, **loader_kwargs)

    def infinite_batches():
        epoch = 0
        while True:
            train_sampler.set_epoch(epoch)
            yield from train_loader
            epoch += 1

    batch_iter = infinite_batches()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len * dp
    log0(f"global batch = {args.batch_size} x {args.grad_accum} (accum) x {dp} (dp) x {args.seq_len} "
         f"= {tokens_per_step:,} tokens/step")
    log0("=" * 80)

    # pp: bf16 은 autocast 로 처리 (stage 사이에는 residual stream 이 fp32 로 전달됨)
    # tp: FSDP2 MixedPrecisionPolicy 가 bf16 계산을 담당하므로 autocast 불필요
    use_autocast = args.strategy == "pp" and device.type == "cuda"

    def autocast():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast)

    @torch.no_grad()
    def evaluate():
        model.eval()
        total = torch.zeros(2, device=device)  # [loss 합, 개수]
        for i, (x, y) in enumerate(val_loader):
            if i >= args.eval_iters:
                break
            x, y = x.to(device), y.to(device)
            if args.strategy == "tp":
                _, loss = model(x, y)
                total += torch.stack([loss.float(), torch.ones((), device=device)])
            else:
                losses = []
                with autocast():
                    # schedule.eval: backward 없이 forward 만 pipeline 으로 실행
                    if is_first:
                        schedule.eval(x, target=y if is_last else None, losses=losses)
                    else:
                        schedule.eval(target=y if is_last else None, losses=losses)
                if is_last:
                    total += torch.stack([torch.stack(losses).float().sum(), torch.tensor(float(len(losses)), device=device)])
        # tp: 같은 TP 그룹의 rank 들은 같은 값 -> 평균에 영향 없음 / pp: 마지막 stage 만 값이 있음
        dist.all_reduce(total, op=dist.ReduceOp.SUM)
        model.train()
        return (total[0] / total[1].clamp(min=1)).item()

    # ---------------- 학습 루프 ----------------
    model.train()
    t0 = time.time()
    for step in range(args.max_steps):
        lr = cosine_lr(step, args)
        for g in opt.param_groups:
            g["lr"] = lr

        loss_sum = torch.zeros((), device=device)  # 로깅용 loss 합
        loss_cnt = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            x, y = next(batch_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

            if args.strategy == "tp":
                # 마지막 micro-batch 에서만 dp(노드 간) gradient reduce-scatter. TP all-reduce 는 매번 일어남
                model.set_requires_gradient_sync(micro == args.grad_accum - 1)
                _, loss = model(x, y)
                (loss / args.grad_accum).backward()
                loss_sum += loss.detach()
                loss_cnt += 1
            else:
                # schedule.step: batch 를 n_microbatches 로 쪼개 forward/backward 를 pipeline 으로 실행
                #   첫 stage 만 입력(x)을, 마지막 stage 만 정답(target)을 넘깁니다.
                #   다른 stage 는 앞 stage 로부터 activation 을 P2P 로 받습니다.
                losses = []
                with autocast():
                    if is_first:
                        schedule.step(x, target=y if is_last else None, losses=losses)
                    else:
                        schedule.step(target=y if is_last else None, losses=losses)
                if is_last:
                    loss_sum += torch.stack(losses).detach().float().sum()
                    loss_cnt += len(losses)

        if args.strategy == "tp":
            # gradient 는 FSDP(dp) 와 TP 가 이미 동기화함. 섞인 mesh 를 처리하는 직접 구현 clipping
            grad_norm = clip_grad_norm(params, args.grad_clip, world_size)
        else:
            # pp: 같은 stage 를 가진 dp rank 들(노드 안 4장)끼리 gradient 평균 (= DDP 가 하던 일을 직접)
            #   schedule 은 micro-batch 평균까지 해 주므로, grad_accum 과 dp 로 한 번 더 나눔
            handles = [dist.all_reduce(p.grad, op=dist.ReduceOp.SUM, group=dp_group, async_op=True)
                       for p in params if p.grad is not None]
            for h in handles:
                h.wait()
            for p in params:
                if p.grad is not None:
                    p.grad.div_(dp * args.grad_accum)
            # 전체 norm = 모든 stage 의 제곱합. 같은 stage 의 dp 복제본은 n_copies=dp 로 중복 제거
            grad_norm = clip_grad_norm(params, args.grad_clip, world_size, n_copies=dp)
        opt.step()
        opt.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == args.max_steps - 1:
            stats = torch.stack([loss_sum, loss_cnt])
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t0) / (args.log_interval if step > 0 else 1)
            t0 = time.time()
            tok_per_sec = tokens_per_step / dt
            mfu = tok_per_sec * flops_per_token / (world_size * peak_flops)
            # 메모리는 "모든 GPU 중 최댓값" 을 출력합니다.
            #   pp 는 stage 마다 들고 있는 층/activation 이 달라 GPU 별 사용량이 다르기 때문
            #   (예: 마지막 stage 는 lm_head 출력(logits) 이 커서 더 많이 씀). OOM 기준은 가장 많이 쓰는 GPU 입니다.
            mem_t = torch.tensor(torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0,
                                 device=device)
            dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            mem = mem_t.item()
            log0(
                f"step {step:5d}/{args.max_steps} | loss {(stats[0] / stats[1]).item():.4f} | lr {lr:.2e} "
                f"| gnorm {grad_norm.item():.2f} | {dt * 1000:.0f} ms/step | {tok_per_sec:,.0f} tok/s "
                f"| MFU {mfu * 100:.1f}% | mem {mem:.1f}GiB"
            )

        if (step > 0 and step % args.eval_interval == 0) or step == args.max_steps - 1:
            val_loss = evaluate()
            log0(f"[eval] step {step} | val_loss {val_loss:.4f} | val_ppl {math.exp(min(val_loss, 20)):.2f}")

    log0("training finished.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
