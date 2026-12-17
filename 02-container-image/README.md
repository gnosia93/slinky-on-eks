# 2. 학습용 컨테이너 이미지

## 왜 커스텀 이미지가 필요한가?

Slinky에서 **Slurm 컴퓨트 노드는 Kubernetes Pod(slurmd 컨테이너)** 입니다.
`sbatch`/`srun`으로 실행한 job은 **slurmd 컨테이너 안에서** 실행되므로, 학습에 필요한 Python, PyTorch, DeepSpeed가 slurmd 이미지에 들어 있어야 합니다.

```
┌─ GPU 노드 (g6.12xlarge, EKS NVIDIA AMI) ───────────────────────────┐
│  NVIDIA 드라이버 / Container Toolkit  ──(libcuda, /dev/nvidia*)──┐ │
│                                                                  ▼ │
│  ┌─ slurmd Pod ───────────────────────────────────────────────┐    │
│  │  ghcr.io/slinkyproject/slurmd:26.05-ubuntu26.04 (베이스)   │    │
│  │  + /opt/venv (Python 3.12)                                 │    │
│  │      torch 2.15 (CUDA 13 런타임, cuDNN, NCCL 포함)         │    │
│  │      transformers, peft, accelerate, datasets, deepspeed   │    │
│  │                                                            │    │
│  │   slurmd ──▶ job: srun torchrun train.py ...               │    │
│  └────────────────────────────────────────────────────────────┘    │
└────────────────────────────────────────────────────────────────────┘
```

- **CUDA 베이스 이미지가 필요 없습니다.** PyPI의 torch 휠에 CUDA 런타임, cuDNN, NCCL이 들어 있고, 드라이버는 노드에서 주입됩니다.
- **login 이미지에도 같은 환경을 넣습니다.** 로그인 노드에서 전처리와 디버깅을 할 수 있고, `sbatch` 시점의 `PATH`가 컴퓨트 노드와 같아집니다.
- **DeepSpeed는 `DS_BUILD_OPS=0`으로 설치합니다.** 이미지에 nvcc(CUDA Toolkit)가 없어서 FusedAdam 같은 JIT 커스텀 op는 쓸 수 없습니다. 워크샵 코드는 `torch.optim.AdamW`를 사용하도록 작성했습니다(`zero_allow_untested_optimizer: true`).

## 빌드 방법 A: AWS CodeBuild (권장)

로컬에 Docker가 없어도 되고, Apple Silicon에서 amd64를 에뮬레이션 빌드하는 느린 과정도 피할 수 있습니다.

```bash
source env.sh
./02-container-image/build-with-codebuild.sh     # 약 15~25분
```

스크립트가 하는 일:
1. ECR 리포지토리 2개를 만듭니다 (`<cluster>/slurmd-pytorch`, `<cluster>/login-pytorch`).
2. `Dockerfile`, `requirements.txt`, `buildspec.yml`을 zip으로 묶어 S3에 업로드합니다.
3. CodeBuild용 IAM 역할을 만듭니다(ECR push, S3 read, Logs 권한만 부여).
4. CodeBuild 프로젝트(privileged, `BUILD_GENERAL1_LARGE`)를 만들고 빌드를 시작한 뒤 완료될 때까지 기다립니다.

## 빌드 방법 B: 로컬 Docker buildx

```bash
./02-container-image/build-and-push.sh
```

## 파일 설명

| 파일 | 설명 |
|---|---|
| `Dockerfile` | `BASE_IMAGE` 인자로 slurmd / login 베이스를 선택합니다. uv로 Python 3.12 venv를 `/opt/venv`에 만듭니다. |
| `requirements.txt` | 워크샵에서 검증한 버전으로 고정되어 있습니다. |
| `buildspec.yml` | CodeBuild 빌드 단계 정의 |

## 드라이버 호환성

torch 2.15.0 PyPI 휠은 **CUDA 13** 기반이라 노드 드라이버가 **580 이상**이어야 합니다.
EKS AL2023 NVIDIA AMI(2026-12 기준)는 이 조건을 만족합니다. 이전 AMI를 써야 한다면 `requirements.txt`의 torch를 CUDA 12.x 인덱스에서 받도록 바꾸세요.

```
--extra-index-url https://download.pytorch.org/whl/cu128
```
