# 1. EKS 클러스터 구성

이 단계에서 만드는 것:

```
EKS 클러스터 (slurm-on-eks)
├── system 노드그룹   m6i.2xlarge × 2      ← slurm-operator, slurmctld, slurmrestd, login, cert-manager
├── gpu    노드그룹   g6.12xlarge × 2      ← slurmd (Slurm 컴퓨트 노드). 단일 AZ, taint nvidia.com/gpu
├── 애드온           vpc-cni, coredns, kube-proxy, pod-identity-agent, ebs-csi, efs-csi
├── StorageClass gp3 (기본)               ← slurmctld 상태 저장 PVC
├── EFS + PV/PVC shared-efs               ← 모든 Slurm 노드의 /shared
└── NVIDIA device plugin                  ← 노드에 nvidia.com/gpu 리소스 노출
```

## 1.1 클러스터 생성 (~25분)

```bash
source env.sh
./01-eks-cluster/create-cluster.sh
```

스크립트는 `env.sh` 값으로 `cluster.yaml`을 생성한 뒤 `eksctl create cluster -f cluster.yaml`을 실행합니다.
주요 설계 포인트는 다음과 같습니다.

| 설정 | 이유 |
|---|---|
| `amiFamily: AmazonLinux2023` + GPU 인스턴스 | eksctl이 **EKS 최적화 NVIDIA AMI**를 자동으로 고릅니다. 드라이버와 NVIDIA Container Toolkit이 미리 설치되어 있어서 GPU Operator가 필요 없습니다. |
| GPU 노드그룹 `availabilityZones: [단일 AZ]` | 노드 간 NCCL 통신 지연을 줄이고 AZ 간 전송 비용을 없앱니다. |
| `taints: nvidia.com/gpu=true:NoSchedule` | GPU 노드에 GPU 워크로드(slurmd)만 올라가게 합니다. |
| `privateNetworking: true` | 노드는 private subnet에 둡니다. 인터넷(HF Hub, ghcr.io) 접근은 NAT를 거칩니다. |
| `volumeSize: 300` | PyTorch 이미지(~10GB)와 컨테이너 레이어용입니다. |

생성 결과를 확인합니다.

```bash
kubectl get nodes -L workload,node.kubernetes.io/instance-type,topology.kubernetes.io/zone
```

## 1.2 스토리지 (gp3 + EFS)

```bash
./01-eks-cluster/setup-storage.sh
```

**왜 EFS가 필요한가?** Slurm은 "모든 노드가 같은 파일시스템을 본다"고 가정합니다.

- `sbatch`로 제출한 디렉터리(코드)가 컴퓨트 노드에도 있어야 합니다.
- job 로그(`*.out`)를 로그인 노드에서 바로 볼 수 있어야 합니다.
- 전처리 데이터, HF 모델 캐시, 체크포인트를 모든 노드가 공유합니다.

`/shared` 디렉터리 구조:

```
/shared
├── workshop/        # 실습 코드 (03-slurm/sync-code.sh 로 복사)
├── data/            # 전처리된 데이터 (wikitext103/, alpaca-qwen2.5-1.5b/)
├── hf_cache/        # HF_HOME - 모델 가중치/토크나이저/데이터셋 캐시
└── outputs/         # 체크포인트, LoRA 어댑터
```

> 💡 수백 GB 이상의 데이터나 대형 체크포인트를 다루는 실제 학습에서는 **FSx for Lustre**를 권장합니다. EFS는 설정이 간단해서 워크샵에 적합합니다.

## 1.3 NVIDIA device plugin

```bash
./01-eks-cluster/install-gpu-plugin.sh
```

```
NODE                                            TYPE          GPU   CPU      MEM
ip-192-168-xx-xx.ap-northeast-2.compute.internal  g6.12xlarge   4     47810m   ...
...
```

`GPU` 열이 모든 노드에서 4로 나오면 성공입니다. 이후 slurmd Pod가 `nvidia.com/gpu: 4`를 요청하면 device plugin이 GPU 4장을 컨테이너에 할당합니다.

> 차트 기본값은 NFD(Node Feature Discovery) 라벨이 있는 노드에만 배포됩니다.
> `nvidia-device-plugin-values.yaml`에서 `affinity: null`로 그 조건을 제거하고, 대신 `workload: slurm-gpu` 라벨로 노드를 선택합니다.

## 트러블슈팅

| 증상 | 확인 |
|---|---|
| GPU 노드그룹이 계속 `CREATING`이고 노드가 안 뜸 | ASG 활동 로그에 `InsufficientInstanceCapacity`(재고 부족)가 있는지 확인하세요([0단계 참고](../00-prerequisites/README.md)). 다른 AZ나 인스턴스 타입으로 노드그룹을 다시 만드세요. `RENDER_ONLY=1 ./01-eks-cluster/create-cluster.sh`로 `cluster.yaml`을 다시 생성한 뒤 `eksctl create nodegroup -f 01-eks-cluster/cluster.yaml --include gpu`를 실행합니다. 서브넷이 없는 AZ(예: g6e용 2b)는 클러스터를 만들 때 `CLUSTER_AZS`에 포함해야 합니다. |
| 인스턴스 타입 변경 (예: g6 → g6e) | 같은 이름의 노드그룹은 덮어쓸 수 없습니다. `eksctl delete nodegroup --name gpu --disable-eviction` 후 다시 만들거나, 다른 이름으로 만드세요. `slurm-values.yaml`의 slurmd 메모리 요청(g6: 160Gi, g6e: 320Gi)도 함께 바꿔야 합니다. |
| `GPU` 열이 비어 있음 | `kubectl -n nvidia-device-plugin get pods -o wide`로 DaemonSet Pod가 GPU 노드에서 Running인지 확인하세요. |
| PVC `shared-efs` Pending | `kubectl describe pvc -n slurm shared-efs`, mount target 상태, 보안 그룹(2049) 확인 |
