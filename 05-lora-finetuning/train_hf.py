"""
train_hf.py - HuggingFace PEFT + Trainer 로 Qwen2.5-7B LoRA 분산 파인튜닝

train_native.py 에서 직접 구현했던 것들이 여기서는 이렇게 대체됩니다.
  LoRALinear / inject_lora   ->  peft.LoraConfig + get_peft_model()
  학습 루프 / 분산 / bf16      ->  transformers.Trainer + TrainingArguments
  어댑터 저장                  ->  trainer.save_model()  (PEFT 포맷)

--strategy
  ddp       : 기본 (torchrun 환경이면 Trainer 가 자동으로 DDP)
  fsdp      : fsdp=True, fsdp_config=configs/fsdp.json  (FSDP2, decoder layer 단위)
  deepspeed : deepspeed=configs/ds_zero{2,3}.json
"""

import argparse
import math
import os

import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

from common import DEFAULT_TARGET_MODULES, SFTCollator

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser(description="LoRA fine-tuning with HF PEFT + Trainer (DDP / FSDP / DeepSpeed)")
    p.add_argument("--strategy", choices=["ddp", "fsdp", "deepspeed"], default="ddp")
    p.add_argument("--zero-stage", type=int, default=2, choices=[2, 3])
    p.add_argument("--model-id", default="Qwen/Qwen2.5-7B")
    p.add_argument("--data-dir", default="/shared/data/alpaca-qwen2.5-7b")
    p.add_argument("--out-dir", default="/shared/outputs/lora-hf")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--target-modules", default=",".join(DEFAULT_TARGET_MODULES))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-steps", type=int, default=20)
    p.add_argument("--no-activation-checkpointing", action="store_true")
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--eval-interval", type=int, default=100)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()
    use_cuda = torch.cuda.is_available()
    is_rank0 = int(os.environ.get("RANK", 0)) == 0

    strategy_kwargs = {}
    if args.strategy == "fsdp":
        strategy_kwargs = dict(fsdp=True, fsdp_config=os.path.join(HERE, "configs", "fsdp.json"))
    elif args.strategy == "deepspeed":
        strategy_kwargs = dict(deepspeed=os.path.join(HERE, "configs", f"ds_zero{args.zero_stage}.json"))

    # ZeRO-2 / ZeRO-3 결과가 서로 덮어쓰지 않도록 디렉토리를 나눈다 (예: deepspeed-zero3)
    tag = args.strategy if args.strategy != "deepspeed" else f"deepspeed-zero{args.zero_stage}"
    out_dir = os.path.join(args.out_dir, tag)
    # ZeRO-3: TrainingArguments 를 모델 로드 "전에" 생성해야 from_pretrained 가
    #         deepspeed.zero.Init 컨텍스트로 가중치를 처음부터 샤딩해서 로드함 (CPU/GPU 메모리 절약)
    targs = TrainingArguments(
        output_dir=out_dir,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.0,
        max_grad_norm=1.0,
        bf16=use_cuda,
        tf32=use_cuda,
        # activation checkpointing (구 gradient_checkpointing). transformers 5.x 이름
        activation_checkpointing=not args.no_activation_checkpointing,
        logging_steps=args.log_interval,
        logging_first_step=True,
        eval_strategy="steps",
        eval_steps=args.eval_interval,
        save_strategy="no",
        report_to="none",
        # 우리 collator 가 필요한 컬럼(input_ids, labels)만 쓰므로 자동 컬럼 제거를 끔
        remove_unused_columns=False,
        dataloader_num_workers=args.num_workers,
        dataloader_pin_memory=use_cuda,
        ddp_find_unused_parameters=False,
        seed=args.seed,
        use_cpu=not use_cuda,  # 로컬 CPU 스모크 테스트용
        **strategy_kwargs,
    )

    if args.strategy == "deepspeed":
        # DeepSpeed 통신 레이어(deepspeed.comm)를 명시적으로 초기화.
        # 이미 torch.distributed 가 초기화돼 있으면 그 프로세스 그룹을 재사용합니다.
        # (ZeRO-3 의 zero.Init 이 모델 생성 시점에 world_size 를 알아야 하기 때문)
        import deepspeed

        deepspeed.init_distributed(dist_backend="nccl" if torch.cuda.is_available() else "gloo")

    tok = AutoTokenizer.from_pretrained(args.model_id)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    # FSDP2 는 그룹 내 dtype 통일이 필요 -> fp32 로 로드하고 Trainer(bf16=True)가 bf16 계산 정책 적용
    load_dtype = torch.bfloat16 if (use_cuda and args.strategy != "fsdp") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=load_dtype, attn_implementation="sdpa")
    model.config.use_cache = False

    # PEFT: 지정한 Linear 레이어들에 LoRA 어댑터를 붙이고 나머지는 자동 freeze
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.target_modules.split(","),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    if is_rank0:
        model.print_trainable_parameters()

    ds = load_from_disk(args.data_dir)
    trainer = Trainer(
        model=model,
        args=targs,
        train_dataset=ds["train"].select_columns(["input_ids", "labels"]),
        eval_dataset=ds["test"].select_columns(["input_ids", "labels"]),
        data_collator=SFTCollator(pad_id),
    )
    trainer.train()
    metrics = trainer.evaluate()
    if is_rank0:
        print(f"[final eval] loss={metrics['eval_loss']:.4f} ppl={math.exp(min(metrics['eval_loss'], 20)):.2f}",
              flush=True)

    # PeftModel 이면 어댑터(adapter_model.safetensors + adapter_config.json)만 저장됨 (수십 MB)
    adapter_dir = os.path.join(out_dir, "adapter")
    trainer.save_model(adapter_dir)
    if is_rank0:
        print(f"[save] LoRA adapter -> {adapter_dir}", flush=True)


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
