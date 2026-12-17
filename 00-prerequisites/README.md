# 0. 사전 준비

## 0.1 필요한 도구

| 도구 | 용도 | 확인 명령 |
|---|---|---|
| AWS CLI v2 | AWS 리소스 생성 | `aws --version` |
| eksctl ≥ 0.230 | EKS 클러스터 생성 | `eksctl version` |
| kubectl | 클러스터 조작 | `kubectl version --client` |
| helm ≥ 3.14 | Slinky / cert-manager / device plugin 설치 (OCI 차트) | `helm version` |
| zip | CodeBuild 소스 압축 | `zip -v` |
| (선택) Docker + buildx | 로컬에서 이미지를 빌드할 때만 | `docker buildx version` |
| (선택) Python 3.12 | 로컬 CPU 스모크 테스트 | `python3 --version` |

macOS 기준 설치 예:

```bash
brew install awscli eksctl kubectl helm
```

## 0.2 AWS 자격 증명과 리전

```bash
aws sts get-caller-identity          # 계정 확인
```

이 워크샵의 모든 스크립트는 `env.sh`를 읽습니다. 리전 기본값은 **서울(ap-northeast-2)** 입니다.

> ⚠️ 셸에 `AWS_REGION`이 이미 설정되어 있어도 `env.sh`는 그 값을 **무시**하고 `WORKSHOP_REGION`(기본 ap-northeast-2)을 사용합니다.
> 의도하지 않은 리전에 리소스가 생성되는 사고를 막기 위해서입니다. 다른 리전을 쓰려면 다음처럼 지정하세요.
> ```bash
> export WORKSHOP_REGION=us-west-2
> export CLUSTER_AZS=us-west-2a,us-west-2b,us-west-2c GPU_AZ=us-west-2a
> source env.sh
> ```

GPU 인스턴스를 제공하는 AZ를 확인합니다.

```bash
aws ec2 describe-instance-type-offerings --region ap-northeast-2 \
  --location-type availability-zone --filters Name=instance-type,Values=g6.12xlarge \
  --query 'InstanceTypeOfferings[].Location' --output text
# ap-northeast-2a  ap-northeast-2c  ap-northeast-2d   (2b 는 미제공)
# g6e.12xlarge: ap-northeast-2a  ap-northeast-2b
```

> ⚠️ **GPU 재고(capacity)는 AZ마다, 시간마다 다릅니다.** 워크샵을 검증할 때 2a에서 g6e.12xlarge가 `InsufficientInstanceCapacity`로 한 대도 뜨지 않은 적이 있습니다.
> 노드그룹이 오랫동안 `CREATING`에 머물면 ASG 활동 로그를 확인하세요.
> ```bash
> aws autoscaling describe-scaling-activities --region $AWS_REGION \
>   --auto-scaling-group-name $(aws eks describe-nodegroup --region $AWS_REGION --cluster-name $CLUSTER_NAME \
>     --nodegroup-name gpu --query 'nodegroup.resources.autoScalingGroups[0].name' --output text) \
>   --max-items 3 --query 'Activities[].StatusMessage'
> ```
> 정해진 날짜에 진행하는 워크샵이라면 **On-Demand Capacity Reservation(ODCR)** 이나 **EC2 Capacity Blocks for ML**로 용량을 미리 확보하는 것을 권장합니다.

## 0.3 서비스 쿼터

| 쿼터 | 필요량 | 확인 |
|---|---|---|
| Running On-Demand G and VT instances (vCPU) | **96** 이상 (48 vCPU × 2대, 4대면 192) | 아래 명령 |
| VPC per Region | 기존 + 1 | |
| Elastic IP | 기존 + 1 (NAT Gateway) | |

```bash
aws service-quotas get-service-quota --region ap-northeast-2 \
  --service-code ec2 --quota-code L-DB2E81BA --query 'Quota.Value'
```

부족하면 Service Quotas 콘솔에서 증설을 요청하세요(승인까지 수 시간에서 하루 정도 걸릴 수 있습니다).

## 0.4 비용 안내 (온디맨드, 대략)

| 리소스 | 수량 | 시간당 |
|---|---|---|
| g6.12xlarge (L4 × 4) | 2 | 약 $4.6 × 2 ≈ **$9.2** |
| (선택) g6e.12xlarge (L40S × 4) | 2 | 약 $10.5 × 2 ≈ $21 |
| m6i.2xlarge | 2 | 약 $0.47 × 2 ≈ $0.9 |
| EKS 컨트롤 플레인 | 1 | $0.10 |
| NAT Gateway, EFS, EBS, ECR | - | 소액 |

> 실습이 끝나면 **반드시** [`06-cleanup`](../06-cleanup/README.md)을 실행하세요. 실습 중간에 쉴 때는 GPU 노드그룹을 0대로 줄일 수 있습니다.
> ```bash
> eksctl scale nodegroup --cluster $CLUSTER_NAME --region $AWS_REGION --name gpu --nodes 0
> ```

## 0.5 (선택) 로컬 CPU 스모크 테스트

GPU 없이도 노트북에서 모든 학습 스크립트(2개 랩 × native/HF × DDP/FSDP/ZeRO-2/ZeRO-3 = 16개 조합)가 한 번씩 정상 동작하는지 검증할 수 있습니다.
코드를 수정한 뒤 클러스터에 올리기 전에 실행해 보세요.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r 02-container-image/requirements.txt
DS_BUILD_OPS=0 pip install --no-build-isolation deepspeed==0.20.3
bash tests/smoke_test_cpu.sh          # 약 5~10분
```

> 환경 구성, 검사 항목 전체(TP/PP 포함 24개), 스크립트를 하나씩 직접 실행하는 방법, 트러블슈팅은 [LOCAL-CPU-TEST.md](../LOCAL-CPU-TEST.md)에 정리했습니다.
