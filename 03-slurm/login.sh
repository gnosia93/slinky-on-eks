#!/usr/bin/env bash
# =============================================================================
# 03-slurm/login.sh - Slurm 로그인 노드(Pod)에 셸로 접속
#   사용: ./login.sh            (대화형 bash)
#         ./login.sh sinfo      (명령 1회 실행)
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"

POD=$(kubectl -n "$SLURM_NAMESPACE" get pods -o name | grep "slurm-login-slinky" | head -1)
[[ -z "$POD" ]] && { echo "로그인 Pod 를 찾을 수 없습니다. kubectl -n $SLURM_NAMESPACE get pods 확인"; exit 1; }

if [[ $# -eq 0 ]]; then
  kubectl -n "$SLURM_NAMESPACE" exec -it "$POD" -- bash -l -c 'cd /shared/workshop 2>/dev/null || cd /shared; exec bash -l'
else
  kubectl -n "$SLURM_NAMESPACE" exec "$POD" -- bash -l -c "cd /shared/workshop 2>/dev/null || cd /shared; $*"
fi
