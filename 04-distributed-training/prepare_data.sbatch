#!/bin/bash
# =============================================================================
# prepare_data.sbatch - WikiText-103 다운로드 + GPT-2 토큰화 (GPU 불필요, 노드 1대)
#   sbatch prepare_data.sbatch
# =============================================================================
#SBATCH --job-name=prep-wikitext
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
export HF_HUB_OFFLINE=0                 # 다운로드 단계이므로 온라인

srun python prepare_data.py --out-dir /shared/data/wikitext103 --num-proc 32
ls -lh /shared/data/wikitext103
