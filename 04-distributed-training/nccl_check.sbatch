#!/bin/bash
# =============================================================================
# nccl_check.sbatch - 2노드 x 4GPU = 8 GPU 간 NCCL all-reduce 점검
#   sbatch nccl_check.sbatch
#   결과: nccl-check-<jobid>.out
# =============================================================================
#SBATCH --job-name=nccl-check
#SBATCH --partition=gpu
#SBATCH --nodes=2                 # 노드 2대 (4대 사용 시: sbatch --nodes=4 ...)
#SBATCH --ntasks-per-node=1       # 노드당 task 1개 (= torchrun 1개, torchrun 이 GPU 수만큼 프로세스 생성)
#SBATCH --gpus-per-node=4         # 노드당 GPU 4장
#SBATCH --cpus-per-task=32
#SBATCH --mem=0                   # 노드 메모리 전체 사용
#SBATCH --exclusive
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out

set -euo pipefail
source "${SLURM_SUBMIT_DIR}/env_dist.sh"

export NCCL_DEBUG=INFO            # NCCL 이 어떤 transport(Socket/P2P/SHM)를 쓰는지 로그로 확인
export NCCL_DEBUG_SUBSYS=INIT,NET

srun --kill-on-bad-exit=1 \
  torchrun \
    --nnodes="${SLURM_NNODES}" \
    --nproc-per-node="${GPUS_PER_NODE}" \
    --rdzv-id="${SLURM_JOB_ID}" \
    --rdzv-backend=c10d \
    --rdzv-endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
    nccl_check.py
