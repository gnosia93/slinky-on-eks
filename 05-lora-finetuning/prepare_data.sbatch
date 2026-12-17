#!/bin/bash
# =============================================================================
# prepare_data.sbatch - Qwen2.5-7B 다운로드(캐시 워밍) + Alpaca SFT 토큰화 (노드 1대)
#   sbatch prepare_data.sbatch
#   sbatch prepare_data.sbatch --model-id Qwen/Qwen3-1.7B-Base --out-dir /shared/data/alpaca-qwen3
# =============================================================================
#SBATCH --job-name=prep-alpaca
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
export PATH=/opt/venv/bin:$PATH
export HF_HOME=/shared/hf_cache
export HF_HUB_OFFLINE=0
# (gated 모델을 쓰는 경우) export HF_TOKEN=hf_xxx

srun python prepare_data.py --num-proc 32 "$@"
