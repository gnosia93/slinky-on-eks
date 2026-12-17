#!/usr/bin/env bash
# =============================================================================
# 02-container-image/build-and-push.sh
#   PyTorch 가 포함된 slurmd / login 이미지를 빌드하여 ECR 에 push 합니다.
#
#   - EKS 노드는 x86_64 이므로 --platform linux/amd64 로 빌드합니다.
#     (Apple Silicon Mac 에서는 QEMU 에뮬레이션으로 빌드되어 느릴 수 있습니다.
#      x86_64 EC2 인스턴스에서 빌드하는 것을 권장합니다)
#   - 이미지 크기가 약 10GB 이므로 업로드 대역폭이 충분한 곳에서 실행하세요.
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

echo ">>> ECR 리포지토리 생성 (이미 있으면 건너뜀)"
for repo in "${CLUSTER_NAME}/slurmd-pytorch" "${CLUSTER_NAME}/login-pytorch"; do
  aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$repo" >/dev/null 2>&1 \
    || aws ecr create-repository --region "$AWS_REGION" --repository-name "$repo" \
         --image-scanning-configuration scanOnPush=false >/dev/null
done

echo ">>> ECR 로그인"
aws ecr get-login-password --region "$AWS_REGION" | docker login --username AWS --password-stdin "$ECR_REGISTRY"

# buildx builder 준비 (멀티 플랫폼 빌드용)
docker buildx inspect slurm-builder >/dev/null 2>&1 || docker buildx create --name slurm-builder --use >/dev/null
docker buildx use slurm-builder

build() {
  local base="$1" target="$2"
  echo ">>> build: ${base} -> ${target}"
  docker buildx build \
    --platform linux/amd64 \
    --build-arg BASE_IMAGE="${base}" \
    -t "${target}" \
    --push \
    .
}

# slurmd 와 login 은 같은 Dockerfile, 다른 베이스 이미지
build "ghcr.io/slinkyproject/slurmd:${SLURM_IMAGE_TAG}" "${SLURMD_IMAGE_REPO}:${IMAGE_TAG}"
build "ghcr.io/slinkyproject/login:${SLURM_IMAGE_TAG}"  "${LOGIN_IMAGE_REPO}:${IMAGE_TAG}"

echo ""
echo "완료:"
echo "  ${SLURMD_IMAGE_REPO}:${IMAGE_TAG}"
echo "  ${LOGIN_IMAGE_REPO}:${IMAGE_TAG}"
