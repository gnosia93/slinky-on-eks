#!/bin/bash
# =============================================================================
# train_hf.sbatch - Qwen2.5-7B LoRA 분산 파인튜닝 (HF PEFT + Trainer)
#
# 사용법 (추가 인자는 train_hf.py 로 전달)
#   sbatch train_hf.sbatch                                   # DDP (기본)
#   sbatch train_hf.sbatch --strategy fsdp                   # FSDP2
#   sbatch train_hf.sbatch --strategy deepspeed --zero-stage 2
#   sbatch train_hf.sbatch --strategy deepspeed --zero-stage 3
#   sbatch train_hf.sbatch --max-steps 100                   # 빠른 실습용
# =============================================================================
#SBATCH --job-name=lora-hf
#SBATCH --partition=gpu
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env_dist.sh"

srun --kill-on-bad-exit=1 \
  torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc-per-node="${GPUS_PER_NODE}" \
    --rdzv-id="${SLURM_JOB_ID}" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    train_hf.py \
      --model-id Qwen/Qwen2.5-7B \
      --data-dir /shared/data/alpaca-qwen2.5-7b \
      --out-dir /shared/outputs/lora-hf \
      "$@"
