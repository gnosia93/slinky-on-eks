#!/usr/bin/env bash
# =============================================================================
# env.sh - 워크샵 공통 환경 변수
#   모든 스크립트가 이 파일을 source 합니다:  source ./env.sh
#   값을 바꾸고 싶으면 export 로 먼저 지정하거나 이 파일을 수정하세요.
# =============================================================================

# ---- AWS / 클러스터 ----------------------------------------------------------
# 주의: 셸에 이미 설정된 AWS_REGION 에 영향받지 않도록 WORKSHOP_REGION 으로만 변경합니다.
#   다른 리전 사용 시:  export WORKSHOP_REGION=us-west-2 && source env.sh
export AWS_REGION="${WORKSHOP_REGION:-ap-northeast-2}"     # 기본: 서울 리전
export AWS_DEFAULT_REGION="$AWS_REGION"
export CLUSTER_NAME="${CLUSTER_NAME:-slurm-on-eks}"
# 클러스터 서브넷을 만들 AZ 목록 (g6.12xlarge 가 있는 AZ 를 포함해야 함)
#   서울: g6.12xlarge 는 2a / 2c / 2d, g6e.12xlarge 는 2a / 2b 에서 제공
#   (g6e 를 쓰려면 CLUSTER_AZS 에 2b 를 포함하세요. 재고 부족(InsufficientInstanceCapacity) 시 다른 AZ 시도)
export CLUSTER_AZS="${CLUSTER_AZS:-${AWS_REGION}a,${AWS_REGION}c,${AWS_REGION}d}"
# GPU 노드는 "단일 AZ" 에 배치 -> 노드 간 지연시간 최소화 + AZ 간 데이터 전송 비용 없음
export GPU_AZ="${GPU_AZ:-${AWS_REGION}a}"

# ---- GPU 노드 그룹 -----------------------------------------------------------
# g6.12xlarge  = NVIDIA L4   (24GB) x 4, 48 vCPU, 192 GiB, 40 Gbps
# g6e.12xlarge = NVIDIA L40S (48GB) x 4, 48 vCPU, 384 GiB, 100 Gbps  (메모리 여유, 재고가 적을 수 있음)
export GPU_INSTANCE_TYPE="${GPU_INSTANCE_TYPE:-g6.12xlarge}"
export GPU_NODE_COUNT="${GPU_NODE_COUNT:-2}"      # 2대 x 4 GPU = 8 GPU
export GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
export SYSTEM_INSTANCE_TYPE="${SYSTEM_INSTANCE_TYPE:-m6i.2xlarge}"   # controller/login/operator 용

# ---- Slinky (Slurm Operator) -------------------------------------------------
export SLINKY_VERSION="${SLINKY_VERSION:-1.3.0}"            # helm chart 버전
export SLURM_IMAGE_TAG="${SLURM_IMAGE_TAG:-26.05-ubuntu26.04}"   # Slurm 26.05 / Ubuntu 26.04
export SLURM_NAMESPACE="${SLURM_NAMESPACE:-slurm}"

# ---- 컨테이너 이미지 (ECR) ----------------------------------------------------
export AWS_ACCOUNT_ID="${AWS_ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text 2>/dev/null)}"
export ECR_REGISTRY="${AWS_ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
export SLURMD_IMAGE_REPO="${ECR_REGISTRY}/${CLUSTER_NAME}/slurmd-pytorch"
export LOGIN_IMAGE_REPO="${ECR_REGISTRY}/${CLUSTER_NAME}/login-pytorch"
export IMAGE_TAG="${IMAGE_TAG:-${SLURM_IMAGE_TAG}-torch2.15}"

# ---- 공유 스토리지 -------------------------------------------------------------
export EFS_NAME="${EFS_NAME:-${CLUSTER_NAME}-shared}"

# 스크립트 위치 기준 저장소 루트
export WORKSHOP_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
