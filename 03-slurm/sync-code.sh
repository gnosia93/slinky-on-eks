#!/usr/bin/env bash
# =============================================================================
# 03-slurm/sync-code.sh - 실습 코드를 공유 스토리지(/shared/workshop)로 복사
#   로그인 Pod 를 통해 EFS 에 복사하면 모든 컴퓨트 노드(slurmd Pod)에서도 같은 경로로 보입니다.
#   코드를 수정했다면 다시 실행하세요.
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"

POD=$(kubectl -n "$SLURM_NAMESPACE" get pods -o name | grep "slurm-login-slinky" | head -1 | sed 's|pod/||')
[[ -z "$POD" ]] && { echo "로그인 Pod 를 찾을 수 없습니다."; exit 1; }

kubectl -n "$SLURM_NAMESPACE" exec "$POD" -- mkdir -p /shared/workshop /shared/data /shared/outputs /shared/hf_cache
# tar 로 묶어서 전송 (kubectl cp 와 동일한 방식, __pycache__ 등 제외)
tar -C "$WORKSHOP_ROOT" --exclude='__pycache__' --exclude='*.pyc' -czf - \
    04-distributed-training 05-lora-finetuning \
  | kubectl -n "$SLURM_NAMESPACE" exec -i "$POD" -- tar -C /shared/workshop -xzf -
kubectl -n "$SLURM_NAMESPACE" exec "$POD" -- ls -la /shared/workshop
echo "복사 완료 -> /shared/workshop"
