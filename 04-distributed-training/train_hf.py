"""
train_hf.py - HuggingFace Trainer API 로 GPT-2(기본 large 774M)를 처음부터 사전학습

train_native.py 와 "같은 데이터 / 같은 모델 크기 / 같은 하이퍼파라미터"를 사용하되,
학습 루프·분산 처리·mixed precision·체크포인트를 모두 HF Trainer(+ accelerate)에 맡깁니다.

--strategy 에 따라 TrainingArguments 의 설정만 바뀝니다. 학습 코드 자체는 동일합니다.
  ddp       : 아무 옵션도 주지 않으면 torchrun 환경에서 Trainer 가 자동으로 DDP 사용
  fsdp      : fsdp=True + fsdp_config=configs/fsdp.json  (FSDP2, GPT2Block 단위 샤딩)
  deepspeed : deepspeed=configs/ds_zero{2,3}.json        (ZeRO stage 2 또는 3)

native 와 비교해 볼 포인트
  - native: no_sync / set_requires_gradient_sync / engine.backward 를 직접 호출해야 함
  - HF    : 위 처리를 Trainer 가 전부 대신 -> 전략 전환이 "설정 한 줄"로 끝남
"""

import argparse
import json
import math
import os
import time

import torch
from transformers import GPT2Config, GPT2LMHeadModel, Trainer, TrainerCallback, TrainingArguments

from data import TokenBinDataset
from model import MODEL_PRESETS

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="GPT-2 pre-training with HF Trainer (DDP / FSDP / DeepSpeed)")
    p.add_argument("--strategy", choices=["ddp", "fsdp", "deepspeed"], default="ddp")
    p.add_argument("--zero-stage", type=int, default=2, choices=[2, 3])
    p.add_argument("--data-dir", default="/shared/data/wikitext103")
    p.add_argument("--out-dir", default="/shared/outputs/gpt2-hf")
    p.add_argument("--model-size", choices=list(MODEL_PRESETS), default="large")
    p.add_argument("--n-layer", type=int, default=None)
    p.add_argument("--n-head", type=int, default=None)
    p.add_argument("--n-embd", type=int, default=None)
    p.add_argument("--activation-checkpointing", action="store_true")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=2)  # native 와 동일 (주석 참고)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=1000)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--min-lr", type=float, default=6e-5)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--max-eval-samples", type=int, default=320, help="평가에 사용할 최대 시퀀스 수")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save", action="store_true", help="학습 종료 시 모델 저장")
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()
    L, H, E = MODEL_PRESETS[args.model_size]  # native 와 같은 프리셋 사용
    args.n_layer = args.n_layer or L
    args.n_head = args.n_head or H
    args.n_embd = args.n_embd or E
    return args


class ThroughputCallback(TrainerCallback):
    """native 버전과 비교할 수 있도록 tokens/sec 를 로그에 추가하는 콜백."""

    def __init__(self, tokens_per_step: int):
        self.tokens_per_step = tokens_per_step
        self.last_time = None
        self.last_step = 0

    def on_log(self, args, state, control, logs=None, **kwargs):
        now = time.time()
        if self.last_time is not None and state.global_step > self.last_step and logs is not None:
            steps = state.global_step - self.last_step
            dt = (now - self.last_time) / steps
            logs["ms_per_step"] = round(dt * 1000, 1)
            logs["tokens_per_sec"] = int(self.tokens_per_step / dt)
            if torch.cuda.is_available():
                logs["max_mem_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        self.last_time, self.last_step = now, state.global_step


def main():
    args = parse_args()
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_rank0 = int(os.environ.get("RANK", 0)) == 0
    use_cuda = torch.cuda.is_available()

    # ---------------- 전략별 설정 ----------------
    strategy_kwargs = {}
    if args.strategy == "fsdp":
        # fsdp=True 로 켜고 세부 설정은 json 에서 (version=2 -> FSDP2)
        strategy_kwargs = dict(fsdp=True, fsdp_config=os.path.join(HERE, "configs", "fsdp.json"))
    elif args.strategy == "deepspeed":
        strategy_kwargs = dict(deepspeed=os.path.join(HERE, "configs", f"ds_zero{args.zero_stage}.json"))
    # ddp: 별도 설정 불필요. torchrun 이 설정한 WORLD_SIZE>1 을 보고 Trainer 가 DDP 로 감쌈

    # 주의: DeepSpeed ZeRO-3 사용 시 TrainingArguments 를 "모델 생성 전에" 만들어야
    #       from_pretrained 가 zero.Init 으로 파라미터를 바로 샤딩해서 로드할 수 있습니다.
    #       (여기선 랜덤 초기화라 영향은 작지만, LoRA 실습처럼 큰 사전학습 모델 로드 시 중요)
    targs = TrainingArguments(
        output_dir=os.path.join(args.out_dir, args.strategy),
        # --- 배치 ---
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_steps=args.max_steps,
        # --- 옵티마이저 / 스케줄 (native 버전과 동일하게 맞춤) ---
        learning_rate=args.lr,
        lr_scheduler_type="cosine_with_min_lr",
        # min_lr 대신 비율(min_lr_rate)로 지정: {"min_lr": ...} 는 DeepSpeed 옵티마이저 래퍼에서
        # optimizer.defaults 접근 오류가 나는 transformers 이슈가 있어 비율 방식을 사용
        lr_scheduler_kwargs={"min_lr_rate": args.min_lr / args.lr},
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        adam_beta1=0.9,
        adam_beta2=0.95,
        max_grad_norm=1.0,
        # --- 정밀도: bf16 autocast (L40S / L4 = Ada 아키텍처 bf16 지원) ---
        bf16=use_cuda,
        tf32=use_cuda,
        activation_checkpointing=args.activation_checkpointing or None,
        # --- 로깅 / 평가 / 저장 ---
        logging_steps=args.log_interval,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=args.eval_interval,
        save_strategy="no",  # 중간 체크포인트는 생략 (마지막에만 --save 로 저장)
        report_to="none",  # wandb/tensorboard 비활성화 (필요하면 "tensorboard")
        # --- 데이터로더 ---
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=use_cuda,
        dataloader_drop_last=True,
        # --- DDP ---
        ddp_find_unused_parameters=False,  # 모든 파라미터가 매 step 사용됨 -> 탐색 비용 제거
        seed=args.seed,
        # GPU 가 없는 로컬 스모크 테스트에서만 CPU 분산(gloo) 모드로 강제 (macOS 의 MPS 자동 선택 방지)
        use_cpu=not use_cuda,
        **strategy_kwargs,
    )

    if args.strategy == "deepspeed":
        # DeepSpeed 통신 레이어(deepspeed.comm)를 명시적으로 초기화.
        # 이미 torch.distributed 가 초기화돼 있으면 그 프로세스 그룹을 재사용합니다.
        # (ZeRO-3 의 zero.Init 이 모델 생성 시점에 world_size 를 알아야 하기 때문)
        import deepspeed

        deepspeed.init_distributed(dist_backend="nccl" if torch.cuda.is_available() else "gloo")

    # ---------------- 데이터 ----------------
    meta = json.load(open(os.path.join(args.data_dir, "meta.json")))
    train_ds = TokenBinDataset(os.path.join(args.data_dir, "train.bin"), args.seq_len, hf_format=True)
    val_ds = TokenBinDataset(os.path.join(args.data_dir, "val.bin"), args.seq_len, hf_format=True)
    if len(val_ds) > args.max_eval_samples:
        val_ds = torch.utils.data.Subset(val_ds, range(args.max_eval_samples))

    # ---------------- 모델 ----------------
    # native 의 GPTConfig 와 같은 크기. dropout 은 0 으로 맞춤
    config = GPT2Config(
        vocab_size=meta["vocab_size"],
        n_positions=args.seq_len,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=meta["eos_token_id"],
        eos_token_id=meta["eos_token_id"],
    )
    # attn_implementation="sdpa": PyTorch scaled_dot_product_attention(FlashAttention 커널) 사용
    model = GPT2LMHeadModel._from_config(config, attn_implementation="sdpa")
    if is_rank0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[hf] strategy={args.strategy} world_size={world_size} params={n_params / 1e6:.1f}M", flush=True)

    tokens_per_step = args.batch_size * args.grad_accum * args.seq_len * world_size
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        callbacks=[ThroughputCallback(tokens_per_step)],
    )

    trainer.train()
    metrics = trainer.evaluate()
    if is_rank0:
        print(f"[final eval] loss={metrics['eval_loss']:.4f} ppl={math.exp(min(metrics['eval_loss'], 20)):.2f}",
              flush=True)

    if args.save:
        # FSDP(FULL_STATE_DICT) / ZeRO-3(gather_16bit_weights) 모두 rank0 에 전체 가중치를 모아 저장
        trainer.save_model(os.path.join(args.out_dir, args.strategy, "final"))


def cleanup_distributed():
    """학습 종료 시 프로세스 그룹 정리.

    호출하지 않으면 프로세스 종료 중에 NCCL watchdog 스레드가 이미 내려간 CUDA 드라이버를 건드려
    'CUDA error: driver shutting down' 같은 (무해하지만 혼란스러운) 오류 로그가 찍힙니다.
    """
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
    cleanup_distributed()
