#!/bin/bash
# =============================================================================
# train_native.sbatch - GPT-2 Large(774M) 분산 사전학습 (native PyTorch)
#
# 사용법 (추가 인자는 train_native.py 로 그대로 전달됩니다)
#   sbatch train_native.sbatch                                  # DDP (기본)
#   sbatch train_native.sbatch --strategy fsdp                  # FSDP2
#   sbatch train_native.sbatch --strategy deepspeed --zero-stage 2
#   sbatch train_native.sbatch --strategy deepspeed --zero-stage 3
#   sbatch --nodes=2 train_native.sbatch --max-steps 200        # 노드 수/스텝 변경
#
# 동작 구조
#   sbatch ─▶ (첫 노드에서 이 스크립트 실행) ─▶ srun 이 노드마다 torchrun 1개 실행
#        ─▶ torchrun 이 노드당 GPU 수(4)만큼 python 프로세스 생성 ─▶ 총 8 rank (2노드 x 4)
# =============================================================================
#SBATCH --job-name=gpt2-native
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
    train_native.py \
      --data-dir /shared/data/wikitext103 \
      --out-dir /shared/outputs/gpt2-native \
      "$@"
