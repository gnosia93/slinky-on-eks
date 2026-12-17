#!/bin/bash
# =============================================================================
# generate.sbatch - 학습된 LoRA 어댑터로 추론 (GPU 1장)
#   sbatch generate.sbatch /shared/outputs/lora-native/ddp/adapter
#   sbatch generate.sbatch /shared/outputs/lora-hf/fsdp/adapter --merge
# =============================================================================
#SBATCH --job-name=lora-generate
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out

set -euo pipefail
export PATH=/opt/venv/bin:$PATH
export HF_HOME=/shared/hf_cache
export HF_HUB_OFFLINE=1
export USE_HUB_KERNELS=0   # Hub 커스텀 커널 비활성화 (env_dist.sh 설명 참고)

ADAPTER="${1:?usage: sbatch generate.sbatch <adapter_dir> [--merge]}"
shift
srun python generate.py --model-id Qwen/Qwen2.5-7B --adapter "$ADAPTER" "$@"
