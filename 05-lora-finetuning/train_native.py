"""
train_native.py - "순수 PyTorch" 로 LoRA 를 직접 구현해서 Qwen2.5-7B 를 분산 파인튜닝

PEFT 라이브러리 없이 LoRA 의 동작 원리를 코드로 보여주는 것이 목적입니다.
(HF 의 AutoModelForCausalLM 은 "사전학습 가중치를 불러오는 용도"로만 사용)

────────────────────────────────────────────────────────────────────────────────
LoRA (Low-Rank Adaptation, Hu et al. 2021) 요약
────────────────────────────────────────────────────────────────────────────────
  기존 Linear:  y = W x                      (W: d_out x d_in, 고정/freeze)
  LoRA 적용:    y = W x + (alpha / r) * B A x
                  A: r x d_in  (랜덤 초기화)
                  B: d_out x r (0 으로 초기화 -> 학습 시작 시점에는 원래 모델과 동일)
  - r(rank) 은 8~64 정도로 작게 -> 학습 파라미터가 전체의 1% 미만
  - optimizer state(Adam m, v)도 LoRA 파라미터에 대해서만 생김 -> 메모리 대폭 절약
  - 학습 후 W' = W + (alpha/r) B A 로 병합하면 추론 비용 증가 없음

────────────────────────────────────────────────────────────────────────────────
3가지 분산 전략 (--strategy)
────────────────────────────────────────────────────────────────────────────────
  ddp       : 베이스 모델(bf16, 7B 기준 15GB)을 각 GPU 에 복제. LoRA gradient 만 all-reduce
              -> 통신량이 매우 작아(수 MB) 노드 간 TCP 네트워크에서도 효율이 좋음
  fsdp      : FSDP2 로 디코더 레이어 단위 샤딩. 7B 이상 큰 모델을 LoRA 할 때 필요
              (FSDP2 는 한 그룹 안의 파라미터 dtype 이 같아야 하므로 레이어별로 fp32 변환 후 샤딩하고
               MixedPrecisionPolicy 로 bf16 계산. GPU 에 통째로 올리지 않는 것이 핵심)
  deepspeed : ZeRO stage 2/3. stage 3 은 베이스 모델 파라미터까지 샤딩

저장 형식: PEFT 와 100% 호환되는 adapter_model.safetensors + adapter_config.json
  -> generate.py 에서 PeftModel.from_pretrained() 로 그대로 로딩 가능 (HF 버전과 동일하게 사용)
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
from datasets import load_from_disk
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import DEFAULT_TARGET_MODULES, SFTCollator, get_decoder_layers


def parse_args():
    p = argparse.ArgumentParser(description="LoRA fine-tuning with native PyTorch (DDP / FSDP2 / DeepSpeed)")
    p.add_argument("--strategy", choices=["ddp", "fsdp", "deepspeed"], default="ddp")
    p.add_argument("--zero-stage", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--model-id", default="Qwen/Qwen2.5-7B")
    p.add_argument("--data-dir", default="/shared/data/alpaca-qwen2.5-7b")
    p.add_argument("--out-dir", default="/shared/outputs/lora-native")
    # LoRA 하이퍼파라미터
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default=",".join(DEFAULT_TARGET_MODULES))
    # 학습 하이퍼파라미터
    # 7B + L4 24GB 기준. global batch = 4 x 2 x 8 GPU = 64 시퀀스
    p.add_argument("--batch-size", type=int, default=4, help="GPU 당 micro batch")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1, help=">0 이면 epochs 대신 이 step 수만큼 학습")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--no-activation-checkpointing", action="store_true",
                   help="activation checkpointing 끄기 (메모리↑ 속도↑)")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


# =============================================================================
# LoRA 구현 (이 파일의 핵심)
# =============================================================================
class LoRALinear(nn.Module):
    """기존 nn.Linear 를 감싸서 저랭크 어댑터(A, B)를 더하는 모듈.

    파라미터 이름을 PEFT 와 동일하게(lora_A.weight / lora_B.weight) 맞춰서
    저장한 어댑터를 PEFT 로도 그대로 불러올 수 있게 했습니다.
    """

    def __init__(self, base: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        self.base = base  # 원래 Linear (requires_grad=False 로 고정됨)
        self.r = r
        self.scaling = alpha / r  # 업데이트 크기 조절. r 을 바꿔도 lr 을 덜 바꿔도 되게 함
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        # LoRA 파라미터는 fp32 로 생성 (작아서 메모리 부담 없음 + optimizer 안정성)
        self.lora_A = nn.Linear(base.in_features, r, bias=False, device=base.weight.device, dtype=torch.float32)
        self.lora_B = nn.Linear(r, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        # PEFT 와 동일한 초기화: A = Kaiming uniform, B = 0  ->  초기 출력 = 원래 모델 출력
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base(x)
        # 어댑터 경로: x -> dropout -> A (d_in -> r) -> B (r -> d_out) -> * scaling
        # dtype 맞춤: autocast 가 없는 경우(FSDP/DeepSpeed)에도 안전하도록 A 의 dtype 으로 캐스팅
        lora_out = self.lora_B(self.lora_A(self.lora_dropout(x.to(self.lora_A.weight.dtype))))
        return result + (lora_out * self.scaling).to(result.dtype)


def inject_lora(model: nn.Module, target_modules: list[str], r: int, alpha: int, dropout: float) -> int:
    """모델 안의 nn.Linear 중 이름이 target_modules 에 있는 것을 LoRALinear 로 교체.

    Returns: 교체된 레이어 수
    """
    replaced = 0
    # list() 로 미리 복사: 순회 중에 모듈 트리를 수정하기 때문
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                setattr(parent, child_name, LoRALinear(child, r, alpha, dropout))
                replaced += 1
    return replaced


def lora_named_parameters(model: nn.Module):
    """LoRA 파라미터만 (이름, 파라미터) 로 반환."""
    return [(n, p) for n, p in model.named_parameters() if "lora_" in n]


# =============================================================================
# 분산 유틸
# =============================================================================
def setup_distributed():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=device)
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo")
    return rank, local_rank, world_size, device


def log0(*args):
    if int(os.environ.get("RANK", 0)) == 0:
        print(*args, flush=True)


def lr_at(step: int, total: int, args) -> float:
    """linear warmup -> cosine decay to 0"""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, total - args.warmup_steps)
    return args.lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))


def all_reduce_sum(t: torch.Tensor) -> torch.Tensor:
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return t


# =============================================================================
# 전략별 래핑
# =============================================================================
def wrap_model(model, device, args, total_steps):
    trainable = [p for p in model.parameters() if p.requires_grad]

    if args.strategy == "ddp":
        from torch.nn.parallel import DistributedDataParallel as DDP

        model = model.to(device)
        # frozen 파라미터는 DDP 가 gradient 버킷에서 자동 제외 -> LoRA gradient 만 all-reduce
        model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr,
                                weight_decay=0.0, fused=device.type == "cuda")
        return model, opt

    if args.strategy == "fsdp":
        from torch.distributed.device_mesh import init_device_mesh
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        # 주의: model.to(device) 를 먼저 하지 않습니다!
        #   7B 를 fp32 로 GPU 에 통째로 올리면 30GB -> L4(22GB)에서 즉시 OOM.
        #   fully_shard() 는 CPU 에 있는 파라미터를 "그 레이어만" GPU 로 옮긴 뒤 1/N 로 샤딩하므로
        #   레이어 단위로 호출하면 GPU 메모리 피크가 레이어 1개 분량으로 제한됩니다.
        mesh = init_device_mesh(device.type, (dist.get_world_size(),))
        mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) \
            if device.type == "cuda" else MixedPrecisionPolicy()
        # 디코더 레이어마다 샤딩 -> frozen 가중치 + LoRA 가중치가 같은 그룹으로 묶여 all-gather 됨
        # FSDP2 는 파라미터 단위(per-parameter) 샤딩이라 requires_grad 가 섞여 있어도 문제 없음
        for layer in get_decoder_layers(model):
            # FSDP2 는 그룹 내 원본 dtype 이 같아야 함: bf16 베이스 + fp32 LoRA -> 레이어 전체를 fp32 로.
            # 레이어 단위로 올리므로 CPU 메모리도 "bf16 모델 + 레이어 1개 fp32" 만 필요
            layer.float()
            fully_shard(layer, mesh=mesh, mp_policy=mp)
        # 아직 CPU 에 남은 파라미터(embedding, norm, lm_head)도 fp32 로 맞춘 뒤 root 샤딩
        for p in model.parameters():
            if p.device.type == "cpu":
                p.data = p.data.float()
        fully_shard(model, mesh=mesh, mp_policy=mp)
        # 버퍼(rotary inv_freq 등)도 GPU 로
        for name, buf in model.named_buffers():
            if buf.device.type == "cpu":
                buf.data = buf.data.to(device)
        # 주의: fully_shard 이후의 파라미터(DTensor)로 optimizer 를 만들어야 함
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        return model, opt

    # deepspeed
    import deepspeed

    ds_config = {
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_clipping": args.grad_clip,
        "bf16": {"enabled": device.type == "cuda"},
        "zero_optimization": {
            "stage": args.zero_stage,
            "overlap_comm": True,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50_000_000,
            "stage3_prefetch_bucket_size": 50_000_000,
            "stage3_param_persistence_threshold": 100_000,
        },
        "scheduler": {
            "type": "WarmupCosineLR",
            "params": {"total_num_steps": total_steps, "warmup_num_steps": args.warmup_steps,
                       "warmup_type": "linear", "warmup_min_ratio": 0.0, "cos_min_ratio": 0.0},
        },
        "zero_allow_untested_optimizer": True,  # torch AdamW 사용 (FusedAdam JIT 빌드 회피)
        "steps_per_print": 10**9,
    }
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    engine, opt, _, _ = deepspeed.initialize(model=model, optimizer=opt, config=ds_config)
    return engine, opt


# =============================================================================
# 어댑터 저장 (PEFT 호환 포맷)
# =============================================================================
def save_adapter(model, args, rank):
    """LoRA 가중치만 모아서 rank0 에서 저장. 모든 rank 가 호출해야 함(collective)."""
    from safetensors.torch import save_file

    if args.strategy == "ddp":
        params = lora_named_parameters(model.module)
    elif args.strategy == "deepspeed":
        params = lora_named_parameters(model.module)  # engine.module = 원래 모델
    else:
        params = lora_named_parameters(model)  # FSDP2 는 이름에 prefix 를 붙이지 않음

    state = {}
    if args.strategy == "deepspeed" and args.zero_stage == 3:
        import deepspeed
        # ZeRO-3 는 파라미터가 GPU 들에 쪼개져 있으므로 임시로 모아서(all-gather) 읽는다.
        # 주의 1) 직전 eval 의 prefetch 로 "INFLIGHT" 상태인 파라미터가 남아 있으면
        #         GatheredParameters 종료 시 "Cannot partition a param in flight" 에러가 난다.
        #         empty_partition_cache() 로 prefetch 캐시를 먼저 비워준다.
        # 주의 2) 파라미터마다 따로 gather 하면 collective 가 392번 → 한 번에 모은다.
        #         (LoRA 파라미터는 합쳐도 ~160MB 라 한 번에 모아도 메모리 부담이 없다)
        model.empty_partition_cache()
        with deepspeed.zero.GatheredParameters([p for _, p in params]):
            for name, p in params:
                state["base_model.model." + name] = p.data.detach().to(torch.float32).cpu().contiguous()
    else:
        for name, p in params:
            if args.strategy == "fsdp":
                t = p.full_tensor()  # DTensor 샤드 all-gather (collective)
            else:
                t = p.data
            # PEFT 키 형식: base_model.model.<원래 모듈 경로>.lora_A.weight
            state["base_model.model." + name] = t.detach().to(torch.float32).cpu().contiguous()

    if rank == 0:
        # ZeRO-2 / ZeRO-3 결과가 서로 덮어쓰지 않도록 디렉토리를 나눈다 (예: deepspeed-zero3)
        tag = args.strategy if args.strategy != "deepspeed" else f"deepspeed-zero{args.zero_stage}"
        out = os.path.join(args.out_dir, tag, "adapter")
        os.makedirs(out, exist_ok=True)
        save_file(state, os.path.join(out, "adapter_model.safetensors"))
        # adapter_config.json 은 PEFT 의 LoraConfig 로 생성 (로딩 시 필요한 메타데이터)
        from peft import LoraConfig

        LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
            target_modules=args.target_modules.split(","), task_type="CAUSAL_LM",
            base_model_name_or_path=args.model_id,
        ).save_pretrained(out)
        log0(f"[save] LoRA adapter ({len(state)} tensors) -> {out}")
    dist.barrier()


@torch.no_grad()
def evaluate(model, loader, device, autocast_ctx):
    model.eval()
    total = torch.zeros(2, device=device)  # [loss*tokens 합, tokens 합]
    for batch in loader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with autocast_ctx:
            loss = model(**batch).loss
        n_tok = (batch["labels"][:, 1:] != -100).sum()  # 실제 loss 에 쓰인 응답 토큰 수
        total[0] += loss.float() * n_tok
        total[1] += n_tok
    all_reduce_sum(total)
    model.train()
    return (total[0] / total[1].clamp(min=1)).item()


# =============================================================================
# main
# =============================================================================
def main():
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    torch.manual_seed(args.seed)
    log0("=" * 80)
    log0(json.dumps(vars(args), indent=2))

    # ---------------- 토크나이저 / 데이터 ----------------
    tok = AutoTokenizer.from_pretrained(args.model_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ds = load_from_disk(args.data_dir)
    train_ds = ds["train"].select_columns(["input_ids", "labels"])
    test_ds = ds["test"].select_columns(["input_ids", "labels"])
    collator = SFTCollator(pad_id)
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed, drop_last=True)
    test_sampler = DistributedSampler(test_ds, shuffle=False)
    kw = dict(batch_size=args.batch_size, collate_fn=collator, num_workers=args.num_workers,
              pin_memory=device.type == "cuda")
    train_loader = DataLoader(train_ds, sampler=train_sampler, drop_last=True, **kw)
    test_loader = DataLoader(test_ds, sampler=test_sampler, **kw)

    steps_per_epoch = len(train_loader) // args.grad_accum
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs
    log0(f"train={len(train_ds):,} test={len(test_ds):,} | steps/epoch={steps_per_epoch} total_steps={total_steps}")

    # ---------------- 모델 로드 ----------------
    # dtype 선택:
    #   GPU : bf16 로드 (7B = 15GB). LoRA 파라미터만 fp32
    #         fsdp 는 wrap_model() 에서 레이어별로 fp32 변환 후 샤딩 (FSDP2 그룹 내 dtype 통일 조건)
    #   CPU 스모크 테스트: fp32
    use_cuda = device.type == "cuda"
    load_dtype = torch.bfloat16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=load_dtype, attn_implementation="sdpa")
    model.config.use_cache = False  # 학습 중에는 KV cache 불필요 (activation checkpointing 과 충돌)

    # 1) 베이스 모델 전체 freeze
    for p in model.parameters():
        p.requires_grad_(False)
    # 2) LoRA 주입 (새로 만든 lora_A/B 만 requires_grad=True)
    n_replaced = inject_lora(model, args.target_modules.split(","), args.lora_r, args.lora_alpha, args.lora_dropout)
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log0(f"LoRA injected into {n_replaced} Linear layers | trainable {n_train / 1e6:.2f}M / "
         f"total {n_total / 1e6:.0f}M ({100 * n_train / n_total:.2f}%)")

    # 3) activation checkpointing: layer 의 중간 activation 을 버리고 backward 때 재계산
    #    -> 메모리를 크게 줄여 batch 를 키울 수 있음 (약 20~30% 연산 증가)
    if not args.no_activation_checkpointing:
        model.activation_checkpointing_enable()  # transformers 기본: use_reentrant=False

    model, opt = wrap_model(model, device, args, total_steps)
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) \
        if (use_cuda and args.strategy == "ddp") else nullcontext()

    # ---------------- 학습 루프 ----------------
    def batches():
        epoch = 0
        while True:
            train_sampler.set_epoch(epoch)
            yield from train_loader
            epoch += 1

    it = batches()
    model.train()
    t0, tok_count = time.time(), torch.zeros((), device=device)
    trainable_params = [p for p in model.parameters() if p.requires_grad]

    for step in range(total_steps):
        if args.strategy != "deepspeed":
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total_steps, args)

        loss_sum = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            batch = {k: v.to(device, non_blocking=True) for k, v in next(it).items()}
            tok_count += batch["attention_mask"].sum()
            last = micro == args.grad_accum - 1

            if args.strategy == "deepspeed":
                loss = model(**batch).loss
                model.backward(loss)
                model.step()
                loss_sum += loss.detach() / args.grad_accum
                continue

            if args.strategy == "ddp":
                ctx = model.no_sync() if not last else nullcontext()
            else:
                model.set_requires_gradient_sync(last)
                ctx = nullcontext()
            with ctx, autocast_ctx:
                # HF 모델이 labels 를 받아 shift + cross entropy(-100 무시) 를 계산
                loss = model(**batch).loss / args.grad_accum
            loss.backward()
            loss_sum += loss.detach()

        if args.strategy != "deepspeed":
            torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if step % args.log_interval == 0 or step == total_steps - 1:
            stats = all_reduce_sum(torch.stack([loss_sum, tok_count.float()]))
            if use_cuda:
                torch.cuda.synchronize()
            dt = time.time() - t0
            lr = opt.param_groups[0]["lr"]
            mem = torch.cuda.max_memory_allocated() / 2**30 if use_cuda else 0.0
            log0(f"step {step:4d}/{total_steps} | loss {stats[0].item() / world_size:.4f} | lr {lr:.2e} "
                 f"| {stats[1].item() / dt:,.0f} tok/s | mem {mem:.1f}GiB")
            t0, tok_count = time.time(), torch.zeros((), device=device)

        if (step > 0 and step % args.eval_interval == 0) or step == total_steps - 1:
            val = evaluate(model, test_loader, device, autocast_ctx)
            log0(f"[eval] step {step} | val_loss {val:.4f} | val_ppl {math.exp(min(val, 20)):.2f}")

    save_adapter(model, args, rank)
    log0("done.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
