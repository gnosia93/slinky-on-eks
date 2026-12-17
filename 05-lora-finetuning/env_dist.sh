#!/bin/bash
# =============================================================================
# env_dist.sh - 모든 분산 학습 sbatch 스크립트가 source 하는 공통 환경 설정
#
# sbatch 스크립트(batch step)는 할당된 노드 중 "첫 번째 노드"에서 실행됩니다.
# 따라서 여기서 구한 IP 가 곧 rank0 노드(rendezvous 서버)의 IP 입니다.
# =============================================================================

# ---- Python 가상환경 (컨테이너 이미지에 설치됨) ----
export PATH=/opt/venv/bin:$PATH

# ---- HuggingFace ----
export HF_HOME=/shared/hf_cache        # 공유 캐시 (prepare 단계에서 미리 다운로드)
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # 학습 중 Hub 접근 금지 -> 16 프로세스 동시 다운로드/rate limit 방지
export HF_DATASETS_OFFLINE="${HF_HUB_OFFLINE}"
export TOKENIZERS_PARALLELISM=false
# transformers 5.x 는 `kernels` 패키지가 있으면 일부 연산(RoPE 등)을 HF Hub 의 커스텀 커널로 바꾸려 합니다.
# 오프라인(HF_HUB_OFFLINE=1) job 에서는 다운로드할 수 없어 실패하므로 끄고 PyTorch 기본 구현을 사용합니다.
export USE_HUB_KERNELS=0

# ---- torchrun rendezvous ----
# Pod IP (VPC CNI 가 할당한 VPC IP). 다른 노드의 Pod 에서 바로 접근 가능
MASTER_ADDR=$(hostname -I 2>/dev/null | awk '{print $1}')
[[ -z "$MASTER_ADDR" ]] && MASTER_ADDR=$(ip -4 -o addr show eth0 | awk '{print $4}' | cut -d/ -f1)
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29500}"
export GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-4}"

# ---- NCCL (노드 간 통신) ----
# g6e/g6 는 NVLink 가 없고(PCIe), 이 워크샵은 EFA 를 쓰지 않으므로 노드 간에는 TCP 소켓을 사용
export NCCL_SOCKET_IFNAME=eth0         # Pod 의 VPC 인터페이스
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
# TCP 처리량 향상: 연결당 소켓 수 x 스레드 수를 늘려 100 Gbps 대역폭을 더 활용
export NCCL_NSOCKS_PERTHREAD="${NCCL_NSOCKS_PERTHREAD:-4}"
export NCCL_SOCKET_NTHREADS="${NCCL_SOCKET_NTHREADS:-2}"
# NCCL 오류 시 hang 대신 빠르게 실패하도록
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

# ---- CUDA 메모리 할당자 ----
# expandable_segments: 블록 크기가 다양한 할당에서 메모리 단편화를 줄여 OOM 가능성을 낮춤
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---- CPU 스레드 ----
# 노드당 32 CPU / 4 GPU 프로세스 -> 프로세스당 OpenMP 스레드 4개 (과도한 스레드 경합 방지)
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "[env] job=${SLURM_JOB_ID} nodes=${SLURM_NNODES} (${SLURM_JOB_NODELIST}) gpus/node=${GPUS_PER_NODE}"
echo "[env] MASTER_ADDR=${MASTER_ADDR}:${MASTER_PORT}  python=$(which python)"
