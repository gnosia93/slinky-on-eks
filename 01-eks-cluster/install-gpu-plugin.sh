#!/usr/bin/env bash
# =============================================================================
# 01-eks-cluster/install-gpu-plugin.sh
#   NVIDIA k8s-device-plugin 설치 -> 노드에 nvidia.com/gpu 리소스를 노출
#
#   EKS NVIDIA AMI 에는 드라이버/Container Toolkit 이 이미 있으므로
#   (무거운 GPU Operator 대신) device plugin 만 설치하면 됩니다.
#   slurmd Pod 가 resources.limits."nvidia.com/gpu: 4" 를 요청하면
#   device plugin 이 GPU 4장을 컨테이너에 할당(/dev/nvidia*)합니다.
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

helm repo add nvdp https://nvidia.github.io/k8s-device-plugin >/dev/null 2>&1 || true
helm repo update nvdp >/dev/null

helm upgrade --install nvidia-device-plugin nvdp/nvidia-device-plugin \
  --namespace nvidia-device-plugin --create-namespace \
  --values nvidia-device-plugin-values.yaml \
  --wait

echo ">>> 노드별 GPU 수 (nvidia.com/gpu)"
for i in $(seq 1 30); do
  READY=$(kubectl get nodes -l workload=slurm-gpu -o jsonpath='{range .items[*]}{.status.allocatable.nvidia\.com/gpu}{"\n"}{end}' | grep -c "${GPUS_PER_NODE}" || true)
  [[ "$READY" -ge "$GPU_NODE_COUNT" ]] && break
  sleep 10
done
kubectl get nodes -l workload=slurm-gpu \
  -o custom-columns='NODE:.metadata.name,TYPE:.metadata.labels.node\.kubernetes\.io/instance-type,GPU:.status.allocatable.nvidia\.com/gpu,CPU:.status.allocatable.cpu,MEM:.status.allocatable.memory'
