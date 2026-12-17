#!/bin/bash
# =============================================================================
# train_parallel.sbatch - GPT-2 Large(774M) 사전학습: Tensor Parallel / Pipeline Parallel (native PyTorch)
#
# 사용법 (추가 인자는 train_parallel.py 로 그대로 전달됩니다)
#   sbatch train_parallel.sbatch --strategy tp                       # TP(노드 안 4장) x FSDP(노드 간 2)
#   sbatch train_parallel.sbatch --strategy pp                       # PP(노드 간 2 stage) x DP(노드 안 4장), 1F1B
#   sbatch train_parallel.sbatch --strategy pp --pp-schedule gpipe   # GPipe 스케줄과 비교
#   sbatch train_parallel.sbatch --strategy tp --max-steps 100       # 빠른 비교
#
# rank 배치
#   torchrun 은 한 노드 안의 프로세스에 "연속된" rank 를 줍니다 (노드 A = 0~3, 노드 B = 4~7).
#   train_parallel.py 는 이 성질을 이용해
#     tp: mesh (dp, tp) -> 같은 노드 4장이 하나의 TP 그룹
#     pp: mesh (pp, dp) -> 같은 노드 4장이 하나의 pipeline stage
#   가 되도록 mesh 를 만듭니다. (TP 는 통신이 잦아서 반드시 노드 안에 있어야 함)
# =============================================================================
#SBATCH --job-name=gpt2-parallel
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
    train_parallel.py \
      --data-dir /shared/data/wikitext103 \
      --out-dir /shared/outputs/gpt2-parallel \
      "$@"
