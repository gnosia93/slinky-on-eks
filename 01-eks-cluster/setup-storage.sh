#!/usr/bin/env bash
# =============================================================================
# 01-eks-cluster/setup-storage.sh
#   1) gp3 StorageClass (기본값) 생성   -> slurmctld StateSaveLocation PVC 용
#   2) EFS 파일시스템 생성 + mount target -> 모든 Slurm 노드가 공유하는 /shared
#   3) EFS 를 가리키는 정적 PV / PVC(shared-efs) 생성 (slurm 네임스페이스)
#
# 왜 공유 스토리지가 필요한가?
#   Slurm 은 "모든 노드가 같은 파일시스템을 본다"는 가정 하에 동작합니다.
#   - sbatch 를 제출한 작업 디렉터리(코드)가 컴퓨트 노드에도 있어야 하고
#   - job 출력 로그(slurm-<jobid>.out)를 로그인 노드에서 바로 볼 수 있어야 하며
#   - 전처리 데이터 / HF 모델 캐시 / 체크포인트를 모든 노드가 함께 써야 합니다.
#   (대규모 학습에서는 처리량이 높은 FSx for Lustre 를 권장. 워크샵에서는 간단한 EFS 사용)
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

# ---------------------------------------------------------------------------
# 1) gp3 기본 StorageClass
# ---------------------------------------------------------------------------
echo ">>> gp3 StorageClass"
kubectl apply -f - <<'EOF'
apiVersion: storage.k8s.io/v1
kind: StorageClass
metadata:
  name: gp3
  annotations:
    storageclass.kubernetes.io/is-default-class: "true"
provisioner: ebs.csi.aws.com
volumeBindingMode: WaitForFirstConsumer   # Pod 가 스케줄된 AZ 에 볼륨 생성
allowVolumeExpansion: true
reclaimPolicy: Delete
parameters:
  type: gp3
  fsType: ext4
EOF
# 기존 gp2 가 default 로 지정돼 있으면 해제
kubectl annotate storageclass gp2 storageclass.kubernetes.io/is-default-class- >/dev/null 2>&1 || true

# ---------------------------------------------------------------------------
# 2) EFS 파일시스템
# ---------------------------------------------------------------------------
VPC_ID=$(aws eks describe-cluster --region "$AWS_REGION" --name "$CLUSTER_NAME" \
  --query 'cluster.resourcesVpcConfig.vpcId' --output text)
VPC_CIDR=$(aws ec2 describe-vpcs --region "$AWS_REGION" --vpc-ids "$VPC_ID" \
  --query 'Vpcs[0].CidrBlock' --output text)
echo ">>> VPC: $VPC_ID ($VPC_CIDR)"

# 보안 그룹: VPC 내부에서 NFS(2049) 허용
SG_NAME="${CLUSTER_NAME}-efs"
SG_ID=$(aws ec2 describe-security-groups --region "$AWS_REGION" \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text)
if [[ "$SG_ID" == "None" || -z "$SG_ID" ]]; then
  SG_ID=$(aws ec2 create-security-group --region "$AWS_REGION" --vpc-id "$VPC_ID" \
    --group-name "$SG_NAME" --description "EFS NFS access for $CLUSTER_NAME" \
    --query 'GroupId' --output text)
  aws ec2 authorize-security-group-ingress --region "$AWS_REGION" --group-id "$SG_ID" \
    --protocol tcp --port 2049 --cidr "$VPC_CIDR" >/dev/null
fi
echo ">>> EFS SG: $SG_ID"

# 파일시스템 (Name 태그로 재사용 -> 스크립트 재실행 가능)
FS_ID=$(aws efs describe-file-systems --region "$AWS_REGION" \
  --query "FileSystems[?Name=='${EFS_NAME}'].FileSystemId | [0]" --output text)
if [[ "$FS_ID" == "None" || -z "$FS_ID" ]]; then
  # Elastic throughput: 사용량에 따라 처리량 자동 확장 (모델 로딩 시 버스트에 유리)
  FS_ID=$(aws efs create-file-system --region "$AWS_REGION" \
    --performance-mode generalPurpose --throughput-mode elastic --encrypted \
    --tags "Key=Name,Value=${EFS_NAME}" --query 'FileSystemId' --output text)
fi
echo ">>> EFS: $FS_ID (available 대기)"
until [[ "$(aws efs describe-file-systems --region "$AWS_REGION" --file-system-id "$FS_ID" \
  --query 'FileSystems[0].LifeCycleState' --output text)" == "available" ]]; do sleep 5; done

# mount target: private subnet(AZ 당 1개)마다 생성
#   eksctl 은 private subnet 에 kubernetes.io/role/internal-elb=1 태그를 붙임
SUBNETS=$(aws ec2 describe-subnets --region "$AWS_REGION" \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=tag:kubernetes.io/role/internal-elb,Values=1" \
  --query 'Subnets[].SubnetId' --output text)
EXISTING=$(aws efs describe-mount-targets --region "$AWS_REGION" --file-system-id "$FS_ID" \
  --query 'MountTargets[].SubnetId' --output text)
for s in $SUBNETS; do
  if ! grep -qw "$s" <<<"$EXISTING"; then
    echo "    mount target -> $s"
    aws efs create-mount-target --region "$AWS_REGION" --file-system-id "$FS_ID" \
      --subnet-id "$s" --security-groups "$SG_ID" >/dev/null
  fi
done
echo ">>> mount target 준비 대기"
until [[ -z "$(aws efs describe-mount-targets --region "$AWS_REGION" --file-system-id "$FS_ID" \
  --query "MountTargets[?LifeCycleState!='available'].MountTargetId" --output text)" ]]; do sleep 10; done

# ---------------------------------------------------------------------------
# 3) 정적 PV / PVC
#    access point 없이 파일시스템 루트를 직접 마운트 -> root 로 실행되는 Slurm job 이
#    별도 UID/GID 매핑 없이 읽기/쓰기 가능 (워크샵 단순화를 위한 선택)
# ---------------------------------------------------------------------------
kubectl create namespace "$SLURM_NAMESPACE" --dry-run=client -o yaml | kubectl apply -f -
sed "s/__FS_ID__/${FS_ID}/; s/__NAMESPACE__/${SLURM_NAMESPACE}/" shared-efs-pv.yaml | kubectl apply -f -
kubectl -n "$SLURM_NAMESPACE" get pvc shared-efs
echo "완료: EFS ${FS_ID} -> PVC ${SLURM_NAMESPACE}/shared-efs"
