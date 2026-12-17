# =============================================================================
# Slinky slurmd / login 이미지 + PyTorch 학습 환경
#
# Slinky(Slurm Operator)는 slurmd(컴퓨트 노드)와 login 노드를 "컨테이너"로 실행합니다.
# Slurm job 은 slurmd 컨테이너 "안에서" 실행되므로, 학습에 필요한 Python/PyTorch 가
# slurmd 이미지에 들어 있어야 합니다. login 이미지에도 같은 환경을 넣어 두면
#   - 로그인 노드에서 데이터 전처리/디버깅이 가능하고
#   - sbatch 시 PATH 등의 환경 변수가 컴퓨트 노드와 일치합니다.
#
# 같은 Dockerfile 로 BASE_IMAGE 만 바꿔서 두 이미지를 빌드합니다 (build-and-push.sh 참고).
#   slurmd: ghcr.io/slinkyproject/slurmd:26.05-ubuntu26.04
#   login : ghcr.io/slinkyproject/login:26.05-ubuntu26.04
# =============================================================================
ARG BASE_IMAGE=ghcr.io/slinkyproject/slurmd:26.05-ubuntu26.04
FROM ${BASE_IMAGE}

# ---------------------------------------------------------------------------
# 1) 기본 유틸리티
#    - git/curl: HF Hub, 디버깅
#    - iproute2: `ip addr` 로 Pod 네트워크 인터페이스(eth0) 확인
#    - numactl/htop: CPU 바인딩/모니터링 (선택)
# ---------------------------------------------------------------------------
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      ca-certificates curl git iproute2 iputils-ping numactl htop less vim-tiny \
 && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# 2) Python 3.12 가상환경 (uv 로 생성)
#    Ubuntu 26.04 의 시스템 Python 버전에 의존하지 않도록 uv 가 관리하는
#    standalone Python 3.12 를 /opt/python 에 설치하고 /opt/venv 에 venv 생성
# ---------------------------------------------------------------------------
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH=/opt/venv/bin:${PATH}
RUN uv venv --python 3.12 /opt/venv

# ---------------------------------------------------------------------------
# 3) PyTorch + HuggingFace 스택
#    torch 휠에 CUDA 런타임/cuDNN/NCCL 이 포함되어 있으므로 CUDA 베이스 이미지가 필요 없음.
#    GPU 드라이버(libcuda.so, libnvidia-ml.so)는 런타임에 NVIDIA Container Toolkit 이
#    호스트(EKS GPU AMI)에서 컨테이너로 주입합니다.
# ---------------------------------------------------------------------------
COPY requirements.txt /tmp/requirements.txt
RUN uv pip install --no-cache -r /tmp/requirements.txt

# ---------------------------------------------------------------------------
# 4) DeepSpeed
#    - setup.py 가 torch 를 import 하므로 torch 설치 "후"에 --no-build-isolation 으로 설치
#    - DS_BUILD_OPS=0: CUDA 커스텀 op 를 미리 빌드하지 않음 (nvcc 가 없으므로)
#      워크샵 코드는 torch AdamW 를 사용하므로 FusedAdam 등 커스텀 op 가 필요 없음
# ---------------------------------------------------------------------------
RUN DS_BUILD_OPS=0 uv pip install --no-cache --no-build-isolation deepspeed==0.20.3

# ---------------------------------------------------------------------------
# 5) 학습 관련 기본 환경 변수
#    HF_HOME           : 모델/데이터셋 캐시를 공유 스토리지(EFS)에 둠 -> 노드 간 공유
#    NCCL_SOCKET_IFNAME: Pod 의 기본 네트워크 인터페이스(VPC CNI = eth0)로 NCCL 통신
#    (job 스크립트에서 다시 설정하므로 여기서는 기본값 역할)
# ---------------------------------------------------------------------------
ENV HF_HOME=/shared/hf_cache \
    TOKENIZERS_PARALLELISM=false \
    USE_HUB_KERNELS=0 \
    NCCL_SOCKET_IFNAME=eth0 \
    PYTHONUNBUFFERED=1

# 이미지 빌드 시 간단한 import 검증 (GPU 없이도 동작)
RUN python -c "import torch, transformers, peft, accelerate, datasets, deepspeed; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, '| transformers', transformers.__version__, \
'| peft', peft.__version__, '| deepspeed', deepspeed.__version__)"
