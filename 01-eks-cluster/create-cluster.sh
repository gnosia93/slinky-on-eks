#!/usr/bin/env bash
# =============================================================================
# 01-eks-cluster/create-cluster.sh
#   eksctl 로 EKS 클러스터 + 노드그룹 2개(system, gpu)를 생성합니다. (약 20~25분)
#
#   system 노드그룹 (m6i.2xlarge x 2)
#     - slurm-operator, slurmctld(컨트롤러), slurmrestd, login, cert-manager 등
#   gpu 노드그룹 (기본 g6e.12xlarge x 2 = L40S GPU 8장)
#     - slurmd(Slurm 컴퓨트 노드) Pod 가 노드당 1개씩 실행됨
#     - taint(nvidia.com/gpu=true:NoSchedule) 로 GPU 노드에는 GPU 워크로드만 올라가게 함
#     - 단일 AZ 배치 + private subnet
# =============================================================================
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$(dirname "$0")"

# AZ 목록을 YAML 배열 형식으로 변환:  a,c,d -> ["a", "c", "d"]
AZS_YAML="[\"$(echo "$CLUSTER_AZS" | sed 's/,/", "/g')\"]"

cat > cluster.yaml <<EOF
# 자동 생성 파일 (create-cluster.sh). 직접 수정하지 말고 env.sh 를 수정하세요.
apiVersion: eksctl.io/v1alpha5
kind: ClusterConfig

metadata:
  name: ${CLUSTER_NAME}
  region: ${AWS_REGION}
  # version 을 생략하면 eksctl 이 해당 시점의 EKS 기본 버전을 사용합니다.

availabilityZones: ${AZS_YAML}

# IRSA(OIDC) 활성화 - 일부 애드온/컨트롤러용
iam:
  withOIDC: true

# EKS 관리형 애드온
addons:
  - name: vpc-cni              # Pod 에 VPC IP 할당 (Pod 간 통신 = VPC 네트워크 그대로)
  - name: coredns
  - name: kube-proxy
  - name: eks-pod-identity-agent
  - name: aws-ebs-csi-driver   # slurmctld 상태 저장용 PVC (gp3)
    useDefaultPodIdentityAssociations: true
  - name: aws-efs-csi-driver   # /shared 공유 스토리지 (코드, 데이터, 체크포인트, HF 캐시)
    useDefaultPodIdentityAssociations: true

managedNodeGroups:
  # ---------------------------------------------------------------------------
  # 시스템 노드그룹: Slurm 컨트롤 플레인 + 각종 오퍼레이터
  # ---------------------------------------------------------------------------
  - name: system
    instanceType: ${SYSTEM_INSTANCE_TYPE}
    amiFamily: AmazonLinux2023
    desiredCapacity: 2
    minSize: 2
    maxSize: 3
    volumeSize: 100
    privateNetworking: true
    labels:
      workload: system

  # ---------------------------------------------------------------------------
  # GPU 노드그룹: Slurm 컴퓨트 노드 (slurmd)
  #   amiFamily=AmazonLinux2023 + GPU 인스턴스 -> eksctl 이 EKS 최적화 NVIDIA AMI 자동 선택
  #   (NVIDIA 드라이버 + NVIDIA Container Toolkit 사전 설치)
  # ---------------------------------------------------------------------------
  - name: gpu
    instanceType: ${GPU_INSTANCE_TYPE}
    amiFamily: AmazonLinux2023
    desiredCapacity: ${GPU_NODE_COUNT}
    minSize: 0
    maxSize: ${GPU_NODE_COUNT}
    volumeSize: 300            # 이미지(~10GB) + 컨테이너 레이어 + /tmp 여유
    volumeType: gp3
    privateNetworking: true
    availabilityZones: ["${GPU_AZ}"]
    labels:
      workload: slurm-gpu
    taints:
      - key: nvidia.com/gpu
        value: "true"
        effect: NoSchedule
EOF

if [[ "${RENDER_ONLY:-0}" == "1" ]]; then
  echo "cluster.yaml 생성 완료 (RENDER_ONLY=1 -> 클러스터 생성은 건너뜀)"; exit 0
fi

echo ">>> 생성된 cluster.yaml:"
cat cluster.yaml
echo ""
echo ">>> eksctl create cluster (약 20~25분 소요)"
eksctl create cluster -f cluster.yaml

echo ">>> kubeconfig 업데이트"
aws eks update-kubeconfig --region "$AWS_REGION" --name "$CLUSTER_NAME"
kubectl get nodes -L workload,node.kubernetes.io/instance-type,topology.kubernetes.io/zone
