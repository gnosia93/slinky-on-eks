#!/usr/bin/env bash
# =============================================================================
# 03-slurm/install.sh
#   1) cert-manager          : slurm-operator webhook 인증서 발급
#   2) slurm-operator-crds   : Controller / NodeSet / LoginSet 등 CRD
#   3) slurm-operator        : CRD 를 보고 Slurm 구성요소(Pod)를 생성/관리하는 오퍼레이터
#   4) slurm (클러스터)      : slurmctld + slurmrestd + login + slurmd(NodeSet)
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

echo ">>> [1/4] cert-manager"
helm upgrade --install cert-manager oci://quay.io/jetstack/charts/cert-manager \
  --namespace cert-manager --create-namespace \
  --set crds.enabled=true \
  --set nodeSelector.workload=system \
  --wait

echo ">>> [2/4] slurm-operator CRDs (v${SLINKY_VERSION})"
helm upgrade --install slurm-operator-crds oci://ghcr.io/slinkyproject/charts/slurm-operator-crds \
  --version "${SLINKY_VERSION}"

echo ">>> [3/4] slurm-operator"
helm upgrade --install slurm-operator oci://ghcr.io/slinkyproject/charts/slurm-operator \
  --version "${SLINKY_VERSION}" \
  --namespace slinky --create-namespace \
  --wait
kubectl -n slinky get pods

echo ">>> [4/4] slurm cluster"
kubectl create namespace "$SLURM_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
helm upgrade --install slurm oci://ghcr.io/slinkyproject/charts/slurm \
  --version "${SLINKY_VERSION}" \
  --namespace "$SLURM_NAMESPACE" \
  --values slurm-values.yaml \
  --set "nodesets.gpu.replicas=${GPU_NODE_COUNT}" \
  --set "nodesets.gpu.slurmd.image.repository=${SLURMD_IMAGE_REPO}" \
  --set "nodesets.gpu.slurmd.image.tag=${IMAGE_TAG}" \
  --set "loginsets.slinky.login.image.repository=${LOGIN_IMAGE_REPO}" \
  --set "loginsets.slinky.login.image.tag=${IMAGE_TAG}"

echo ">>> Pod 상태 (slurmd 이미지가 ~10GB 라 첫 pull 에 몇 분 걸립니다)"
kubectl -n "$SLURM_NAMESPACE" get pods -o wide
echo ""
echo "모든 Pod 가 Running 이 되면:  ./login.sh  로 로그인 노드에 접속하세요."
