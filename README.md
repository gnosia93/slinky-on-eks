# Slurm on EKS 워크샵 — 멀티노드 GPU 분산 학습과 LoRA 파인튜닝

Amazon EKS 위에 **Slinky(SchedMD Slurm Operator)** 로 Slurm 클러스터를 올리고,
**g6.12xlarge 2대 (NVIDIA L4 24GB × 8장)** 에서 다음 두 가지 실습을 진행합니다.
(노드 수와 인스턴스 타입은 `env.sh`에서 바꿀 수 있습니다. 예: 4대, g6e.12xlarge(L40S 48GB))

| 실습 | 내용 | 모델 / 데이터 |
|---|---|---|
| **Lab 1. 분산 사전학습** | GPT-2를 처음부터 학습 | **GPT-2 Large (774M)** / WikiText-103 |
| **Lab 2. LoRA 파인튜닝** | 사전학습 LLM 지시어 튜닝 | **Qwen2.5-7B** / Alpaca-cleaned (52K) |

각 실습은 **3가지 분산 방식**을 **2가지 API**로 구현합니다. 모두 같은 데이터와 하이퍼파라미터를 사용합니다.

|  | **native PyTorch** (`train_native.py`) | **HuggingFace** (`train_hf.py`) |
|---|---|---|
| **① PyTorch DDP** | `DistributedDataParallel` | `Trainer` (기본 동작) |
| **② FSDP** | FSDP2 `fully_shard()` | `Trainer` + `fsdp_config` (FSDP2) |
| **③ DeepSpeed** | `deepspeed.initialize()` ZeRO-1/2/3 | `Trainer` + `deepspeed=ds_zero{2,3}.json` |

```bash
# 방식만 바꿔서 같은 job 을 제출합니다
sbatch train_native.sbatch --strategy ddp
sbatch train_native.sbatch --strategy fsdp
sbatch train_native.sbatch --strategy deepspeed --zero-stage 3
sbatch train_hf.sbatch     --strategy fsdp
```

---

## 아키텍처

```mermaid
flowchart TB
    user(["👩‍💻 사용자<br/>(kubectl exec)"])

    subgraph AWS["AWS 리전 (ap-northeast-2)"]
        ecr[("Amazon ECR<br/>slurmd-pytorch / login-pytorch")]
        cb["AWS CodeBuild<br/>(이미지 빌드)"]
        hf[("Hugging Face Hub")]

        subgraph VPC["VPC (eksctl 생성)"]
            subgraph EKS["Amazon EKS"]
                subgraph SYS["system 노드그룹 · m6i.2xlarge × 2"]
                    op["slurm-operator<br/>(+ webhook, cert-manager)"]
                    ctld["slurmctld<br/>(Controller CR)"]
                    rest["slurmrestd"]
                    login["login Pod<br/>(LoginSet CR)<br/>sbatch / squeue"]
                end

                subgraph GPU["gpu 노드그룹 · g6.12xlarge × 2 · 단일 AZ"]
                    direction LR
                    n0["slurmd Pod gpu-0<br/>NVIDIA L4 24GB × 4"]
                    n1["slurmd Pod gpu-1<br/>NVIDIA L4 24GB × 4"]
                end
            end
            efs[("Amazon EFS  /shared<br/>코드 · 데이터 · HF 캐시 · 체크포인트")]
            ebs[("EBS gp3<br/>slurmctld 상태")]
        end
    end

    user --> login
    login -- "작업 제출" --> ctld
    ctld -- "작업 할당" --> n0 & n1
    op -. "CR 감시 / Pod 생성" .-> ctld & login & n0
    n0 <-. "NCCL (TCP, 40 Gbps)" .-> n1
    login & n0 & n1 --- efs
    ctld --- ebs
    cb --> ecr --> n0 & login
    hf -. "준비 단계에서 한 번 다운로드" .-> efs
```

### Slurm job 이 실행되는 흐름

```
 login Pod                slurmctld                  slurmd Pod x 2 (gpu-0, gpu-1)
 ─────────               ──────────                 ─────────────────────────────────────────────
 sbatch train.sbatch ──▶  노드 2대 + GPU 8장 할당 ──▶ [gpu-0] batch 스크립트 실행 (MASTER_ADDR = gpu-0 Pod IP)
                                                        │
                                                        └─ srun (노드당 task 1개)
                                                             ├─ gpu-0: torchrun ─▶ rank 0 1 2 3   (GPU 0~3)
                                                             └─ gpu-1: torchrun ─▶ rank 4 5 6 7   (GPU 0~3)
                                                                   │
                                     노드 안: PCIe / SHM  ◀────────┤  NCCL all-reduce / all-gather
                                     노드 간: TCP 소켓 (eth0) ◀────┘  / reduce-scatter
```

### 3가지 분산 방식 비교 (GPU 한 장의 메모리에 무엇이 있나)

```
                파라미터(P)        그래디언트(G)       옵티마이저 상태(O, Adam m/v)   통신
 DDP           [P P P P]          [G G G G]           [O O O O]                       all-reduce(G)
 ZeRO-1        [P P P P]          [G G G G]           [O · · ·]  ← 1/N                reduce-scatter + all-gather
 ZeRO-2        [P P P P]          [G · · ·]  ← 1/N    [O · · ·]                       reduce-scatter(G) + all-gather(P)
 ZeRO-3/FSDP   [P · · ·]  ← 1/N   [G · · ·]           [O · · ·]                       레이어마다 all-gather(P) + reduce-scatter(G)
```
- **DDP**는 가장 빠르고 단순하지만 GPU마다 모든 상태를 들고 있습니다. GPT-2 Large(774M)는 fp32 파라미터+gradient+Adam만 **12.4GB**라서 L4(24GB)에서 batch를 키우면 바로 OOM이 납니다.
- **FSDP / ZeRO-3**는 이 상태를 8개 GPU에 나눠 GPU당 메모리를 크게 줄입니다(실측 20.4GiB → 8.3GiB). 대신 레이어마다 all-gather를 하므로 40 Gbps TCP 환경에서는 느려집니다. **이 trade-off를 직접 측정하는 것**이 실습 포인트입니다. 실측 결과는 [RESULTS.md](RESULTS.md)에 있습니다.

---

## 워크샵 진행 순서

| 단계 | 디렉터리 | 내용 | 소요 시간 |
|---|---|---|---|
| 0 | [`00-prerequisites`](00-prerequisites/README.md) | 도구 설치, 쿼터 확인, 비용 안내 | 10분 |
| 1 | [`01-eks-cluster`](01-eks-cluster/README.md) | EKS + GPU 노드그룹, EFS, NVIDIA device plugin | 30분 |
| 2 | [`02-container-image`](02-container-image/README.md) | PyTorch가 포함된 slurmd/login 이미지 빌드 (CodeBuild) | 20분 (1단계와 병렬) |
| 3 | [`03-slurm`](03-slurm/README.md) | Slinky Slurm Operator와 Slurm 클러스터 설치 | 15분 |
| 4 | [`04-distributed-training`](04-distributed-training/README.md) | **Lab 1**: GPT-2 분산 사전학습 (DDP / FSDP / DeepSpeed) | 60분 |
| 5 | [`05-lora-finetuning`](05-lora-finetuning/README.md) | **Lab 2**: Qwen2.5 LoRA 파인튜닝 (DDP / FSDP / DeepSpeed) | 60분 |
| — | [`RESULTS.md`](RESULTS.md) | 실제 클러스터에서 측정한 결과와 테스트 중 고친 문제 | — |
| 6 | [`06-cleanup`](06-cleanup/README.md) | 리소스 삭제 | 15분 |

빠른 시작:

```bash
git clone https://github.com/gnosia93/slinky-on-eks.git && cd slinky-on-eks
source env.sh                                   # 리전, 클러스터 이름 등 (기본: 서울)
./01-eks-cluster/create-cluster.sh              # ~25분
./02-container-image/build-with-codebuild.sh    # ~20분 (다른 터미널에서 병렬 실행)
./01-eks-cluster/setup-storage.sh
./01-eks-cluster/install-gpu-plugin.sh
./03-slurm/install.sh
./03-slurm/sync-code.sh
./03-slurm/login.sh                             # 로그인 노드 접속 → 이후 04, 05 실습
```

## 저장소 구조

```
.
├── env.sh                          # 공통 환경 변수 (리전, 인스턴스 타입, 버전)
├── 00-prerequisites/               # 사전 준비
├── 01-eks-cluster/                 # eksctl 클러스터, EFS, GPU device plugin
├── 02-container-image/             # Dockerfile (slurmd/login + PyTorch + DeepSpeed), CodeBuild
├── 03-slurm/                       # Slinky helm values, 설치, 로그인/코드 동기화 스크립트
├── 04-distributed-training/        # Lab 1: GPT-2 사전학습
│   ├── model.py                    #   순수 PyTorch GPT 구현
│   ├── data.py                     #   memmap 토큰 Dataset
│   ├── prepare_data.py/.sbatch     #   WikiText-103 토큰화
│   ├── nccl_check.py/.sbatch       #   멀티노드 NCCL 통신 점검
│   ├── train_native.py/.sbatch     #   native: DDP / FSDP2 / DeepSpeed
│   ├── train_hf.py/.sbatch         #   HF Trainer: DDP / FSDP / DeepSpeed
│   └── configs/                    #   ds_zero2.json, ds_zero3.json, fsdp.json
├── 05-lora-finetuning/             # Lab 2: LoRA
│   ├── common.py                   #   프롬프트 템플릿, SFT collator
│   ├── prepare_data.py/.sbatch     #   Alpaca 토큰화 + 모델 캐시
│   ├── train_native.py/.sbatch     #   LoRA 직접 구현 + DDP / FSDP2 / DeepSpeed
│   ├── train_hf.py/.sbatch         #   PEFT + Trainer
│   ├── generate.py/.sbatch         #   베이스 vs LoRA 응답 비교
│   └── configs/
├── 06-cleanup/
├── tests/smoke_test_cpu.sh         # GPU 없이 노트북에서 모든 조합 검증
└── RESULTS.md                      # 실제 클러스터 테스트 결과
```

## 검증된 소프트웨어 버전

| 구성 요소 | 버전 |
|---|---|
| EKS | 1.37 (eksctl 기본값) / AL2023 NVIDIA AMI (드라이버 580.196) |
| Slinky slurm-operator / Slurm | v1.3.0 / 26.05 (Ubuntu 26.04 이미지) |
| PyTorch | 2.15.0 (CUDA 13 휠) |
| transformers / peft / accelerate / datasets | 5.27.1 / 0.22.0 / 1.16.0 / 5.2.0 |
| DeepSpeed | 0.20.3 |

실제 클러스터에서 측정한 처리량과 결과는 [RESULTS.md](RESULTS.md)를 참고하세요.
