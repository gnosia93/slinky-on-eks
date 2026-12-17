"""
train_native.py - "순수 PyTorch" 학습 루프로 GPT-2(기본 large 774M)를 처음부터 사전학습(pre-training)

하나의 학습 루프로 3가지 분산 학습 방식을 모두 지원합니다. (--strategy 로 선택)

  ┌────────────┬──────────────────────────────────────────────────────────────────────┐
  │ ddp        │ PyTorch DistributedDataParallel                                      │
  │            │  - 모든 GPU 가 "모델 전체"를 복제해서 가짐                            │
  │            │  - backward 중에 gradient 를 all-reduce 하여 평균                    │
  │            │  - 가장 단순하고 빠름. 모델이 GPU 1장에 들어갈 때 사용               │
  ├────────────┼──────────────────────────────────────────────────────────────────────┤
  │ fsdp       │ PyTorch FSDP2 (torch.distributed.fsdp.fully_shard)                   │
  │            │  - 파라미터/gradient/optimizer state 를 모든 GPU 에 1/N 씩 샤딩       │
  │            │  - forward/backward 직전에 해당 블록 파라미터만 all-gather           │
  │            │  - gradient 는 reduce-scatter -> 각 GPU 는 자기 조각만 업데이트      │
  │            │  - GPU 1장에 안 들어가는 큰 모델 학습 시 사용 (= ZeRO-3 와 같은 개념) │
  ├────────────┼──────────────────────────────────────────────────────────────────────┤
  │ deepspeed  │ Microsoft DeepSpeed ZeRO (stage 1/2/3 선택, --zero-stage)            │
  │            │  - stage1: optimizer state 샤딩                                      │
  │            │  - stage2: + gradient 샤딩                                           │
  │            │  - stage3: + parameter 샤딩 (FSDP full shard 와 유사)                │
  │            │  - deepspeed.initialize() 가 반환하는 engine 이 backward/step 담당   │
  └────────────┴──────────────────────────────────────────────────────────────────────┘

실행은 항상 torchrun 으로 합니다 (Slurm 의 srun 이 노드마다 torchrun 을 1개씩 띄움).
torchrun 이 각 프로세스에 아래 환경 변수를 넣어줍니다.
  RANK        : 전체 프로세스 중 내 번호 (0 ~ WORLD_SIZE-1)
  LOCAL_RANK  : 이 노드 안에서 내 번호 (0 ~ 3, 즉 사용할 GPU 번호)
  WORLD_SIZE  : 전체 프로세스 수 (2노드 x 4GPU = 8)
  MASTER_ADDR / MASTER_PORT : rendezvous 주소

로컬 CPU 스모크 테스트(GPU 없는 노트북)도 가능하도록 CUDA 가 없으면 gloo 백엔드/CPU 로 동작합니다.
  예) torchrun --nproc-per-node=2 train_native.py --strategy ddp --n-layer 2 --n-embd 128 ...
"""

import argparse
import json
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler

from data import TokenBinDataset
from model import GPT, MODEL_PRESETS, GPTConfig, estimate_flops_per_token, gpu_peak_flops

# MFU(Model FLOPs Utilization) = 실제 달성 FLOPS / GPU 이론 FLOPS (GPU 종류는 자동 인식)


# ---------------------------------------------------------------------------
# 인자 파싱
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="GPT-2 pre-training with native PyTorch (DDP / FSDP2 / DeepSpeed)")
    # 분산 방식
    p.add_argument("--strategy", choices=["ddp", "fsdp", "deepspeed"], default="ddp")
    p.add_argument("--zero-stage", type=int, default=2, choices=[1, 2, 3], help="DeepSpeed ZeRO stage")
    # 데이터 / 출력
    p.add_argument("--data-dir", default="/shared/data/wikitext103")
    p.add_argument("--out-dir", default="/shared/outputs/gpt2-native")
    # 모델 크기: 프리셋(small 124M / medium 350M / large 774M / xl 1.56B)
    #   --n-layer/--n-head/--n-embd 를 주면 프리셋보다 우선 (스모크 테스트용 초소형 모델 등)
    p.add_argument("--model-size", choices=list(MODEL_PRESETS), default="large")
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--activation-checkpointing", action="store_true", help="블록별 activation checkpointing")
    p.add_argument("--seq-len", type=int, default=1024)
    # 배치: global batch(토큰) = batch_size x grad_accum x seq_len x WORLD_SIZE
    #   기본값: 2 x 8 x 1024 x 8 GPU = 131,072 토큰/step  (GPT-2 large + L4 24GB 기준)
    #   주의: DDP 는 GPU 마다 fp32 파라미터+gradient+Adam 상태(774M x 16B = 12.4GB)를 모두 가지므로
    #         batch 4 에서는 L4(22GB)에서 OOM 이 납니다. FSDP/ZeRO 는 이 12.4GB 를 1/8 로 샤딩합니다.
    p.add_argument("--batch-size", type=int, default=2, help="GPU 1장당 micro batch 크기")
    p.add_argument("--grad-accum", type=int, default=8, help="gradient accumulation 횟수")
    # 옵티마이저 / 스케줄
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    # 로깅 / 평가 / 체크포인트
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--eval-iters", type=int, default=20, help="평가 시 GPU 당 사용할 배치 수")
    p.add_argument("--save", action="store_true", help="학습 종료 시 체크포인트 저장")
    p.add_argument("--num-workers", type=int, default=4, help="DataLoader worker 수 (GPU 당)")
    p.add_argument("--compile", action="store_true", help="torch.compile 사용 (첫 step 컴파일 시간 소요)")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    # 프리셋 적용 (명시한 값이 있으면 그 값을 사용)
    L, H, E = MODEL_PRESETS[args.model_size]
    args.n_layer = args.n_layer or L
    args.n_head = args.n_head or H
    args.n_embd = args.n_embd or E
    return args


# ---------------------------------------------------------------------------
# 분산 초기화 유틸
# ---------------------------------------------------------------------------
def setup_distributed():
    """torchrun 환경변수를 읽어 프로세스 그룹을 초기화하고 (rank, local_rank, world, device) 반환."""
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    if torch.cuda.is_available():
        # 반드시 init_process_group "전에" 내 GPU 를 지정해야 NCCL 통신자가 올바른 GPU 에 생성됨
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"  # GPU 간 통신: NCCL (노드 간은 TCP 소켓 또는 EFA)
    else:
        device = torch.device("cpu")
        backend = "gloo"  # CPU 스모크 테스트용

    # device_id 를 주면 NCCL 통신자를 즉시(eager) 생성 -> 첫 collective 지연/행(hang) 감소
    dist.init_process_group(backend=backend, device_id=device if backend == "nccl" else None)
    return rank, local_rank, world_size, device


def log0(*args, **kwargs):
    """rank 0 에서만 출력 (여러 프로세스가 모두 출력하면 로그가 지저분해짐)."""
    if int(os.environ.get("RANK", 0)) == 0:
        print(*args, **kwargs, flush=True)


def cosine_lr(step: int, args) -> float:
    """linear warmup -> cosine decay (min_lr 까지). GPT-2/3 에서 쓰는 전형적인 스케줄."""
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    if step >= args.max_steps:
        return args.min_lr
    progress = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0
    return args.min_lr + coeff * (args.lr - args.min_lr)


def build_param_groups(model: torch.nn.Module, weight_decay: float):
    """2차원 이상 텐서(Linear/Embedding weight)에만 weight decay 적용, bias/LayerNorm 은 제외."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.dim() >= 2 else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


# ---------------------------------------------------------------------------
# 전략별 모델 래핑
# ---------------------------------------------------------------------------
def wrap_ddp(model, device, args):
    from torch.nn.parallel import DistributedDataParallel as DDP

    model = model.to(device)
    # device_ids: 이 프로세스가 담당하는 GPU. CPU 테스트에서는 None
    model = DDP(model, device_ids=[device.index] if device.type == "cuda" else None)
    opt = torch.optim.AdamW(
        build_param_groups(model, args.weight_decay),
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",  # CUDA fused kernel -> optimizer step 이 빨라짐
    )
    return model, opt


def wrap_fsdp(model, device, args):
    """FSDP2: 블록별로 fully_shard() 를 적용한 뒤 root 모델에도 적용.

    - 블록 단위 샤딩 덕분에 forward 시 "지금 계산하는 블록"의 파라미터만 all-gather 됨
    - MixedPrecisionPolicy:
        param_dtype=bf16  : all-gather 된 파라미터를 bf16 으로 계산 (Tensor Core 활용)
        reduce_dtype=fp32 : gradient reduce-scatter 는 fp32 로 해서 수치 안정성 확보
      -> 샤딩된 원본(master) 파라미터와 optimizer state 는 fp32 로 유지됨
    - FSDP2 의 파라미터는 DTensor(분산 텐서) 이며, optimizer 는 일반 torch.optim 을 그대로 사용
    """
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

    # model.to(device) 를 먼저 하지 않아도 fully_shard() 가 레이어 단위로 GPU 로 옮기면서 샤딩합니다.
    # (큰 모델에서 GPU 에 전체를 올렸다가 OOM 나는 것을 방지하는 습관)
    # 1차원 device mesh = 전체 GPU(8개)에 샤딩. (HSDP 를 원하면 (노드수, GPU수) 2차원 mesh 사용)
    mesh = init_device_mesh(device.type, (dist.get_world_size(),))
    mp = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    for block in model.blocks:
        # reshard_after_forward=True(기본): forward 후 파라미터를 다시 샤딩해 메모리 절약
        #   (backward 때 한 번 더 all-gather 함 = ZeRO-3 동작)
        fully_shard(block, mesh=mesh, mp_policy=mp)
    # root: 임베딩(wte/wpe), ln_f, lm_head(= wte 공유) 를 담당
    fully_shard(model, mesh=mesh, mp_policy=mp)
    model.to(device)  # 남은 버퍼(있다면)를 GPU 로. 샤딩된 파라미터는 이미 GPU 에 있음
    opt = torch.optim.AdamW(build_param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    return model, opt


def wrap_deepspeed(model, device, args):
    """DeepSpeed: 설정(dict)을 코드에서 만들어 deepspeed.initialize() 에 전달.

    주의) 옵티마이저는 DeepSpeed 의 FusedAdam 대신 torch.optim.AdamW 를 넘깁니다.
      DeepSpeed 의 CUDA 커스텀 op(FusedAdam 등)는 실행 시점에 nvcc 로 JIT 컴파일되는데,
      워크샵 이미지에는 CUDA Toolkit(nvcc)이 없기 때문입니다. (pip torch 는 런타임만 포함)
      -> torch 옵티마이저를 쓰려면 zero_allow_untested_optimizer=True 가 필요합니다.
    """
    import deepspeed

    ds_config = {
        # DeepSpeed 는 3개 값 중 2개로 나머지를 검증: train_batch = micro x accum x world
        "train_micro_batch_size_per_gpu": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "gradient_clipping": args.grad_clip,
        # bf16 mixed precision: 모델은 bf16 로 변환, optimizer 의 master weight 는 fp32
        "bf16": {"enabled": device.type == "cuda"},
        "zero_optimization": {
            "stage": args.zero_stage,
            "overlap_comm": True,  # 통신과 계산을 겹쳐 실행
            "contiguous_gradients": True,  # gradient 를 연속 메모리에 모아 단편화 감소
            "reduce_bucket_size": 50_000_000,
            # stage 3 전용 옵션 (다른 stage 에서는 무시됨)
            "stage3_prefetch_bucket_size": 50_000_000,
            "stage3_param_persistence_threshold": 100_000,
        },
        # LR 스케줄러는 DeepSpeed 내장(WarmupCosineLR, 순수 python) 사용 -> engine.step() 에서 자동 갱신
        #   (warmup 시작값이 0 이라 첫 몇 step 의 lr 이 native 스케줄과 아주 약간 다름)
        "scheduler": {
            "type": "WarmupCosineLR",
            "params": {
                "total_num_steps": args.max_steps,
                "warmup_num_steps": args.warmup_steps,
                "warmup_type": "linear",
                "warmup_min_ratio": 0.0,
                "cos_min_ratio": args.min_lr / args.lr,
            },
        },
        "zero_allow_untested_optimizer": True,
        "steps_per_print": 10**9,  # DeepSpeed 자체 로그는 끄고 우리가 직접 출력
        "wall_clock_breakdown": False,
    }
    opt = torch.optim.AdamW(build_param_groups(model, args.weight_decay), lr=args.lr, betas=(0.9, 0.95))
    # engine: DDP/FSDP 의 래퍼 모델에 해당. engine(x) 로 forward, engine.backward(loss), engine.step()
    engine, opt, _, _ = deepspeed.initialize(model=model, optimizer=opt, config=ds_config)
    return engine, opt


# ---------------------------------------------------------------------------
# 평가
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, loader, device, autocast_ctx, eval_iters):
    """검증 loss 를 모든 rank 평균으로 계산. (각 rank 가 서로 다른 val 샘플을 처리)"""
    model.eval()
    total = torch.zeros(2, device=device)  # [loss 합, 배치 수]
    for i, (x, y) in enumerate(loader):
        if i >= eval_iters:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with autocast_ctx:
            _, loss = model(x, y)
        total[0] += loss.float()
        total[1] += 1
    # 모든 rank 의 합을 더한 뒤 나눔 -> 전체 평균
    dist.all_reduce(total, op=dist.ReduceOp.SUM)
    model.train()
    return (total[0] / total[1].clamp(min=1)).item()


# ---------------------------------------------------------------------------
# 체크포인트 저장
# ---------------------------------------------------------------------------
def save_checkpoint(model, args, rank, cfg):
    os.makedirs(args.out_dir, exist_ok=True)
    if args.strategy == "deepspeed":
        # DeepSpeed 고유 포맷 (ZeRO 샤드별 파일). 모든 rank 가 호출해야 함.
        # 단일 파일로 합치려면: python <out_dir>/zero_to_fp32.py <out_dir> model.bin
        model.save_checkpoint(args.out_dir, tag="final")
        log0(f"[save] DeepSpeed checkpoint -> {args.out_dir}/final")
    else:
        # DDP / FSDP 공통: get_model_state_dict 가 래퍼를 벗기고 샤드를 모아 "전체" state dict 생성
        #   full_state_dict=True : FSDP 샤드를 all-gather 하여 일반 텐서로 복원
        #   cpu_offload=True     : GPU 메모리 대신 CPU 로 모음 (rank0 에만 결과 존재)
        # 모든 rank 가 호출해야 하는 collective 연산임에 주의
        from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

        sd = get_model_state_dict(model, options=StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            path = os.path.join(args.out_dir, f"model_{args.strategy}.pt")
            torch.save({"model": sd, "config": cfg.__dict__}, path)
            log0(f"[save] {path}")
    dist.barrier()


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    args = parse_args()
    rank, local_rank, world_size, device = setup_distributed()
    torch.manual_seed(args.seed)  # 모든 rank 동일 seed -> 동일한 초기 가중치
    # TF32: Ampere 이상 GPU 에서 fp32 matmul 을 TF32 Tensor Core 로 가속
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    log0("=" * 80)
    log0(f"strategy={args.strategy}" + (f" (ZeRO-{args.zero_stage})" if args.strategy == "deepspeed" else ""))
    log0(f"world_size={world_size}  nodes={world_size // max(1, torch.cuda.device_count() or 1)}  device={device}")
    log0(json.dumps(vars(args), indent=2))

    # ---------------- 데이터 ----------------
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    train_ds = TokenBinDataset(os.path.join(args.data_dir, "train.bin"), args.seq_len)
    val_ds = TokenBinDataset(os.path.join(args.data_dir, "val.bin"), args.seq_len)
    # DistributedSampler: 데이터셋을 world_size 개로 나눠 각 rank 가 "겹치지 않는" 샘플만 보게 함
    train_sampler = DistributedSampler(train_ds, shuffle=True, seed=args.seed, drop_last=True)
    val_sampler = DistributedSampler(val_ds, shuffle=False, drop_last=False)
    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",  # pinned memory -> GPU 로 비동기 복사 가능
        persistent_workers=args.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, sampler=train_sampler, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, sampler=val_sampler, **loader_kwargs)
    log0(f"train samples={len(train_ds):,}  val samples={len(val_ds):,}  (seq_len={args.seq_len})")

    # ---------------- 모델 ----------------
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

    if args.strategy == "ddp":
        model, opt = wrap_ddp(model, device, args)
    elif args.strategy == "fsdp":
        model, opt = wrap_fsdp(model, device, args)
    else:
        model, opt = wrap_deepspeed(model, device, args)

    if args.compile:
        model = torch.compile(model)

    # DDP 만 autocast 사용. FSDP 는 MixedPrecisionPolicy, DeepSpeed 는 bf16 설정이 대신 처리
    use_autocast = args.strategy == "ddp" and device.type == "cuda"
    autocast_ctx = torch.autocast("cuda", dtype=torch.bfloat16) if use_autocast else nullcontext()

    # ---------------- 학습 루프 ----------------
    def infinite_batches():
        """epoch 경계 없이 배치를 계속 공급. epoch 마다 set_epoch 로 셔플 순서를 바꿈."""
        epoch = 0
        while True:
            train_sampler.set_epoch(epoch)
            for batch in train_loader:
                yield batch
            epoch += 1

    batch_iter = infinite_batches()
    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len * world_size
    log0(f"global batch = {tokens_per_step:,} tokens/step")
    log0("=" * 80)

    model.train()
    t0 = time.time()
    for step in range(args.max_steps):
        # 1) learning rate 갱신 (DeepSpeed 는 내장 스케줄러가 engine.step() 에서 처리)
        lr = cosine_lr(step, args)
        if args.strategy != "deepspeed":
            for g in opt.param_groups:
                g["lr"] = lr

        # 2) gradient accumulation 루프
        loss_accum = torch.zeros((), device=device)
        for micro in range(args.grad_accum):
            x, y = next(batch_iter)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            is_last_micro = micro == args.grad_accum - 1

            if args.strategy == "deepspeed":
                # DeepSpeed: engine 이 accumulation / loss scaling / 통신을 내부적으로 관리
                _, loss = model(x, y)
                model.backward(loss)
                model.step()  # accumulation 경계에서만 실제 optimizer step 수행
                loss_accum += loss.detach() / args.grad_accum
                continue

            # DDP/FSDP: 마지막 micro-batch 에서만 gradient 통신(all-reduce/reduce-scatter)
            #   -> 중간 micro-batch 들은 로컬에 gradient 만 누적해서 통신량 절약
            if args.strategy == "ddp":
                sync_ctx = model.no_sync() if not is_last_micro else nullcontext()
            else:  # fsdp2
                model.set_requires_gradient_sync(is_last_micro)
                sync_ctx = nullcontext()

            with sync_ctx, autocast_ctx:
                _, loss = model(x, y)
                loss = loss / args.grad_accum  # accumulation 평균
            loss.backward()
            loss_accum += loss.detach()

        # 3) gradient clipping + optimizer step (DDP/FSDP)
        if args.strategy != "deepspeed":
            # FSDP2 에서도 그대로 동작 (DTensor 기반으로 전체 norm 계산)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            if hasattr(grad_norm, "full_tensor"):  # FSDP2: DTensor -> 일반 텐서
                grad_norm = grad_norm.full_tensor()
            opt.step()
            opt.zero_grad(set_to_none=True)
        else:
            grad_norm = torch.tensor(model.get_global_grad_norm() or 0.0)
            lr = model.get_lr()[0]

        # 4) 로깅 (모든 rank 의 loss 평균)
        if step % args.log_interval == 0 or step == args.max_steps - 1:
            # SUM 후 나누기 (ReduceOp.AVG 는 NCCL 전용이라 gloo 스모크 테스트와 호환되도록)
            dist.all_reduce(loss_accum, op=dist.ReduceOp.SUM)
            loss_accum /= world_size
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = (time.time() - t0) / (args.log_interval if step > 0 else 1)
            t0 = time.time()
            tok_per_sec = tokens_per_step / dt
            mfu = tok_per_sec * flops_per_token / (world_size * peak_flops)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            log0(
                f"step {step:5d}/{args.max_steps} | loss {loss_accum.item():.4f} | lr {lr:.2e} "
                f"| gnorm {float(grad_norm):.2f} | {dt * 1000:.0f} ms/step | {tok_per_sec:,.0f} tok/s "
                f"| MFU {mfu * 100:.1f}% | mem {mem:.1f}GiB"
            )

        # 5) 주기적 평가
        if (step > 0 and step % args.eval_interval == 0) or step == args.max_steps - 1:
            val_loss = evaluate(model, val_loader, device, autocast_ctx, args.eval_iters)
            log0(f"[eval] step {step} | val_loss {val_loss:.4f} | val_ppl {math.exp(min(val_loss, 20)):.2f}")

    if args.save:
        save_checkpoint(model, args, rank, cfg)

    log0("training finished.")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
