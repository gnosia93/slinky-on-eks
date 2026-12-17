#!/usr/bin/env bash
# =============================================================================
# 06-cleanup/cleanup.sh - 워크샵 리소스 전체 삭제 (과금 중지)
#
#   삭제 대상: Slurm/Helm 릴리스, EFS(데이터 포함!), EFS 보안그룹, EKS 클러스터(노드 포함)
#   ECR 이미지는 기본 유지. 함께 지우려면:  DELETE_ECR=1 ./cleanup.sh
#
#   주의: /shared (EFS) 의 학습 결과/체크포인트도 함께 삭제됩니다. 필요하면 먼저 백업하세요.
# =============================================================================
set -uo pipefail
source "$(dirname "$0")/../env.sh"

read -r -p "클러스터 '${CLUSTER_NAME}' (${AWS_REGION}) 와 EFS '${EFS_NAME}' 를 삭제합니다. 계속할까요? [y/N] " ans
[[ "$ans" == "y" || "$ans" == "Y" ]] || { echo "취소"; exit 0; }

echo ">>> Helm 릴리스 삭제"
helm -n "$SLURM_NAMESPACE" uninstall slurm 2>/dev/null
helm -n slinky uninstall slurm-operator 2>/dev/null
helm uninstall slurm-operator-crds 2>/dev/null
helm -n cert-manager uninstall cert-manager 2>/dev/null
helm -n nvidia-device-plugin uninstall nvidia-device-plugin 2>/dev/null
kubectl -n "$SLURM_NAMESPACE" delete pvc --all --wait=false 2>/dev/null
kubectl delete pv shared-efs --wait=false 2>/dev/null

echo ">>> EFS 삭제"
FS_ID=$(aws efs describe-file-systems --region "$AWS_REGION" \
  --query "FileSystems[?Name=='${EFS_NAME}'].FileSystemId | [0]" --output text)
if [[ -n "$FS_ID" && "$FS_ID" != "None" ]]; then
  for mt in $(aws efs describe-mount-targets --region "$AWS_REGION" --file-system-id "$FS_ID" \
      --query 'MountTargets[].MountTargetId' --output text); do
    aws efs delete-mount-target --region "$AWS_REGION" --mount-target-id "$mt"
  done
  echo "    mount target 삭제 대기"
  while [[ -n "$(aws efs describe-mount-targets --region "$AWS_REGION" --file-system-id "$FS_ID" \
      --query 'MountTargets[].MountTargetId' --output text)" ]]; do sleep 10; done
  aws efs delete-file-system --region "$AWS_REGION" --file-system-id "$FS_ID" && echo "    deleted $FS_ID"
fi

VPC_ID=$(aws eks describe-cluster --region "$AWS_REGION" --name "$CLUSTER_NAME" \
  --query 'cluster.resourcesVpcConfig.vpcId' --output text 2>/dev/null)
if [[ -n "$VPC_ID" && "$VPC_ID" != "None" ]]; then
  SG_ID=$(aws ec2 describe-security-groups --region "$AWS_REGION" \
    --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=${CLUSTER_NAME}-efs" \
    --query 'SecurityGroups[0].GroupId' --output text)
  [[ -n "$SG_ID" && "$SG_ID" != "None" ]] && \
    aws ec2 delete-security-group --region "$AWS_REGION" --group-id "$SG_ID" && echo ">>> SG 삭제 $SG_ID"
fi

echo ">>> EKS 클러스터 삭제 (약 10~15분)"
eksctl delete cluster --region "$AWS_REGION" --name "$CLUSTER_NAME" --wait

if [[ "${DELETE_ECR:-0}" == "1" ]]; then
  echo ">>> ECR 리포지토리 삭제"
  for repo in "${CLUSTER_NAME}/slurmd-pytorch" "${CLUSTER_NAME}/login-pytorch"; do
    aws ecr delete-repository --region "$AWS_REGION" --repository-name "$repo" --force >/dev/null 2>&1 \
      && echo "    deleted $repo"
  done
fi
echo "정리 완료"
