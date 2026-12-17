# 노트북(CPU)에서 워크샵 코드 돌려 보기 — 환경 구성과 실행 방법

GPU 클러스터 없이 **노트북 CPU만으로** 워크샵의 모든 학습 코드를 실행해 볼 수 있습니다.
코드를 고친 뒤 클러스터에 올리기 전에 "에러 없이 한 바퀴 도는지" 확인하는 용도입니다.

- 여러 프로세스(torchrun)를 한 컴퓨터에 띄우고 **gloo 백엔드**로 서로 통신합니다. GPU 대신 CPU를 씁니다.
- 아주 작은 모델과 데이터로 몇 step만 돌립니다. **성능이나 정확도를 측정하는 용도가 아닙니다.**
- 같은 코드 파일(`train_native.py`, `train_hf.py`, `train_parallel.py`, ...)을 그대로 실행합니다. CPU 전용 코드를 따로 두지 않았고, CUDA가 없으면 각 스크립트가 알아서 CPU 모드로 동작합니다(아래 [CPU 모드의 동작 원리](#cpu-모드의-동작-원리)).

---

## 1. 검증한 환경

아래 환경에서 `tests/smoke_test_cpu.sh` 전체(24개 항목)가 통과했습니다.

| 항목 | 값 |
|---|---|
| OS | macOS 27.2.1 (Apple Silicon, arm64) |
| CPU / 메모리 | 12 코어 / 24 GB |
| Python | 3.12.13 (`uv venv --python 3.12`) |
| 패키지 관리 | uv 0.11 (pip도 가능) |
| torch | 2.15.0 (CPU에서는 CUDA 없이 동작) |
| transformers / peft / accelerate / datasets | 5.27.1 / 0.22.0 / 1.16.0 / 5.2.0 |
| deepspeed | 0.20.3 (`DS_BUILD_OPS=0`, `DS_ACCELERATOR=cpu`) |
| 기타 | numpy 2.5.5, safetensors 0.8.0, tokenizers 0.23.3, huggingface-hub 2.7.0 |
| 디스크 | 약 1 GB (HF 캐시: GPT-2 토크나이저, WikiText-103, Alpaca, tiny Qwen2) |
| 네트워크 | **처음 한 번만** 인터넷 필요 (데이터셋, 토크나이저 다운로드) |

> Linux(x86_64) 노트북이나 VM에서도 같은 방법으로 동작합니다. Linux에서는 아래의 macOS 전용 설정(`GLOO_SOCKET_IFNAME=lo0`)이 필요 없습니다.
> Python은 **3.12**를 권장합니다. 컨테이너 이미지(`02-container-image/Dockerfile`)와 같은 버전입니다.

---

## 2. 환경 구성

### 방법 A: uv (권장, 빠름)

```bash
cd slinky-on-eks
# uv 가 없으면: curl -LsSf https://astral.sh/uv/install.sh | sh   (또는 brew install uv)
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r 02-container-image/requirements.txt
# DeepSpeed 는 torch 가 먼저 설치되어 있어야 하고, CUDA 커스텀 op 빌드를 끕니다
DS_BUILD_OPS=0 uv pip install --no-build-isolation deepspeed==0.20.3
```

### 방법 B: pip

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r 02-container-image/requirements.txt
DS_BUILD_OPS=0 pip install --no-build-isolation deepspeed==0.20.3
```

설치를 확인합니다.

```bash
python -c "import torch, transformers, peft, deepspeed; print(torch.__version__, torch.cuda.is_available(), transformers.__version__, peft.__version__, deepspeed.__version__)"
# 2.15.0 False 5.27.1 0.22.0 0.20.3      <- cuda False 가 정상 (CPU 모드)
```

> DeepSpeed가 필요 없으면 설치를 건너뛰고 `SKIP_DEEPSPEED=1`로 실행하세요.

---

## 3. 한 번에 전부 검증: `tests/smoke_test_cpu.sh`

```bash
bash tests/smoke_test_cpu.sh          # 전체 (Lab 1 + Lab 2), 약 10~20분
bash tests/smoke_test_cpu.sh lab1     # 분산 사전학습만
bash tests/smoke_test_cpu.sh lab2     # LoRA 만
SKIP_DEEPSPEED=1 bash tests/smoke_test_cpu.sh   # DeepSpeed 제외
```

| 환경 변수 | 기본값 | 설명 |
|---|---|---|
| `WORK` | `/tmp/slurm-eks-smoke` | 데이터, 출력, 로그를 저장할 디렉터리 |
| `HF_HOME` | `$WORK/hf` | HF 캐시 위치. 이미 받아 둔 캐시가 있으면 그 경로를 지정하세요 |
| `SKIP_DEEPSPEED` | `0` | `1`이면 ZeRO-2/3 조합을 건너뜀 |
| `TINY_MODEL` | `trl-internal-testing/tiny-Qwen2ForCausalLM-2.5` | Lab 2에서 쓰는 초소형 Qwen2 (랜덤 가중치) |
| `DS_ACCELERATOR` | `cpu` | DeepSpeed를 CPU 모드로 실행 |

### 검사 항목 (24개)

| Lab | 항목 | 프로세스 수 |
|---|---|---:|
| Lab 1 | `prepare_data.py` (WikiText-103 앞 20,000줄) | 1 |
| Lab 1 | `train_native.py` × {ddp, fsdp, deepspeed ZeRO-2, ZeRO-3} | 2 |
| Lab 1 | `train_hf.py` × {ddp, fsdp, deepspeed ZeRO-2, ZeRO-3} | 2 |
| Lab 1 | `train_parallel.py` × {tp, pp-1f1b, pp-gpipe} | 4 (2D mesh) |
| Lab 2 | `prepare_data.py` (Alpaca 400개, tiny Qwen2 토크나이저) | 1 |
| Lab 2 | `train_native.py` × {ddp, fsdp, deepspeed ZeRO-2, ZeRO-3} (LoRA 직접 구현) | 2 |
| Lab 2 | `train_hf.py` × {ddp, fsdp, deepspeed ZeRO-2, ZeRO-3} (PEFT + Trainer) | 2 |
| Lab 2 | `generate.py`로 native / HF / native ZeRO-3 어댑터 로딩 확인 | 1 |

출력 예시:

```
[PASS] lab1 prepare_data
[PASS] lab1 native ddp
[PASS] lab1 hf ddp
...
step     7/8 | loss 10.6300 | lr 9.62e-05 | gnorm 0.77 | 2085 ms/step | 982 tok/s | MFU nan% | mem 0.0GiB
[eval] step 7 | val_loss 10.6345 | val_ppl 41542.80
[PASS] lab1 parallel tp
...
[PASS] lab2 generate (native ZeRO-3 adapter)
모든 스모크 테스트 통과. 로그: /tmp/slurm-eks-smoke/*.log
```

- `MFU nan%`, `mem 0.0GiB`는 CPU에서 정상입니다. GPU 이론 성능과 GPU 메모리를 측정할 대상이 없기 때문입니다.
- loss가 10~12 근처에서 거의 줄지 않는 것도 정상입니다. 초소형 랜덤 모델을 8 step만 돌립니다.
- 실패하면 해당 로그의 마지막 40줄을 출력하고 멈춥니다. 전체 로그는 `$WORK/*.log`에 있습니다.

---

## 4. 스크립트를 직접 하나씩 실행하기

스모크 테스트가 하는 일을 손으로 실행하는 방법입니다. 코드 한 부분만 고치고 빠르게 확인할 때 쓰세요.

### 공통 설정

```bash
source .venv/bin/activate
export WORK=/tmp/slurm-eks-smoke HF_HOME=/tmp/slurm-eks-smoke/hf
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false DS_ACCELERATOR=cpu
export GLOO_SOCKET_IFNAME=lo0      # macOS 만. Linux 에서는 생략
```

> ⚠ **zsh(macOS 기본 셸) 주의**: zsh는 `$VAR` 안의 공백으로 인자를 나누지 않습니다. 아래처럼 인자를 변수에 담아 쓰려면 **bash에서 배열**로 쓰거나, 명령에 인자를 직접 적으세요.

### Lab 1: GPT-2 (초소형)

```bash
cd 04-distributed-training
python prepare_data.py --out-dir $WORK/data/wt --max-samples 20000 --num-proc 2

# 공통 인자: 2층, 임베딩 64차원짜리 초소형 GPT
#   bash 라면:  SMALL=(--data-dir $WORK/data/wt --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128 ...)
#              torchrun ... train_native.py --strategy ddp "${SMALL[@]}"

# (1) native: DDP / FSDP2 / DeepSpeed
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29533 train_native.py \
  --strategy fsdp --data-dir $WORK/data/wt --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128 \
  --batch-size 4 --grad-accum 2 --max-steps 8 --warmup-steps 2 --log-interval 4 --eval-interval 4 \
  --eval-iters 2 --num-workers 0
#   --strategy ddp | fsdp | deepspeed (+ --zero-stage 2|3)

# (2) HF Trainer
torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29533 train_hf.py \
  --strategy deepspeed --zero-stage 3 --data-dir $WORK/data/wt --n-layer 2 --n-head 2 --n-embd 64 \
  --seq-len 128 --batch-size 4 --grad-accum 2 --max-steps 8 --warmup-steps 2 --log-interval 4 \
  --eval-interval 4 --num-workers 0 --max-eval-samples 16 --out-dir $WORK/out/lab1-hf
# 주의: --out-dir 기본값은 클러스터의 /shared/outputs/... 입니다. 노트북에서는 꼭 $WORK 아래로 지정하세요.

# (3) 모델 병렬: 4 프로세스로 2D mesh  (tp: dp=2 x tp=2 / pp: pp=2 x dp=2)
torchrun --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29534 train_parallel.py \
  --strategy tp --tp-size 2 --data-dir $WORK/data/wt --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128 \
  --batch-size 4 --grad-accum 2 --max-steps 8 --warmup-steps 2 --log-interval 4 --eval-interval 4 \
  --eval-iters 2 --num-workers 0
torchrun --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29534 train_parallel.py \
  --strategy pp --pp-size 2 --n-microbatches 2 --pp-schedule 1f1b --data-dir $WORK/data/wt \
  --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128 --batch-size 4 --grad-accum 2 --max-steps 8 \
  --warmup-steps 2 --log-interval 4 --eval-interval 4 --eval-iters 2 --num-workers 0
```

> 💡 **CPU에서 정합성 확인하기.** 같은 seed, 같은 데이터, 같은 global batch라면 분산 방식이 달라도 loss가 같아야 합니다.
> `train_native.py --strategy fsdp`(2 프로세스)와 `train_parallel.py --strategy tp --tp-size 2`(4 프로세스, dp=2)에 `--n-layer 4 --n-head 4`를 주고 돌려 보면 step 0 loss가 **10.8372로 같고**, val loss도 소수점 4자리까지 같습니다.

### Lab 2: LoRA (초소형 Qwen2)

```bash
cd 05-lora-finetuning
TINY=trl-internal-testing/tiny-Qwen2ForCausalLM-2.5
python prepare_data.py --model-id $TINY --out-dir $WORK/data/alpaca --max-samples 400 --max-len 128 --num-proc 2

torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29533 train_native.py \
  --strategy ddp --model-id $TINY --data-dir $WORK/data/alpaca --batch-size 4 --grad-accum 2 \
  --max-steps 6 --warmup-steps 1 --log-interval 2 --eval-interval 3 --num-workers 0 --out-dir $WORK/out/lab2-native
#   train_hf.py 도 같은 인자로 실행 가능 (--out-dir 만 바꾸세요)

# 저장된 LoRA 어댑터를 PEFT 로 로딩해서 생성해 보기
python generate.py --model-id $TINY --adapter $WORK/out/lab2-native/ddp/adapter --max-new-tokens 8
```

---

## CPU 모드의 동작 원리

각 학습 스크립트는 `torch.cuda.is_available()`이 False이면 다음과 같이 동작합니다. CPU 전용 분기는 이 정도뿐이고 나머지 코드는 GPU와 같습니다.

| 부분 | GPU (클러스터) | CPU (노트북) | 위치 |
|---|---|---|---|
| 통신 백엔드 | `nccl` | `gloo` | `train_native.py`의 `setup_distributed()` |
| 디바이스 | `cuda:<LOCAL_RANK>` | `cpu` | 같은 곳 |
| FSDP2 / TP / PP device mesh | `init_device_mesh("cuda", ...)` | `init_device_mesh("cpu", ...)`. macOS에서 mesh를 자동으로 만들게 두면 MPS(Apple GPU)를 고르므로 **명시적으로 지정**합니다 | `wrap_fsdp()`, `build_tp()`, `build_pp()` |
| 평균 all-reduce | — | `ReduceOp.AVG`는 NCCL 전용이라 `SUM` 후 나누기로 통일 | 로깅, 평가 |
| HF Trainer | 기본 | `TrainingArguments(use_cpu=True)` | `train_hf.py` |
| HF + DeepSpeed ZeRO-3 | 기본 | Trainer보다 먼저 `deepspeed.init_distributed()`를 호출해야 world size가 2로 잡힘 | `train_hf.py` |
| DeepSpeed | CUDA | `DS_ACCELERATOR=cpu`, 커스텀 op 빌드 안 함(`DS_BUILD_OPS=0`) | 환경 변수 |
| bf16 | Tensor Core | CPU에서도 bf16으로 계산되지만 느립니다 | — |
| torchrun 주소 | Slurm이 정한 `MASTER_ADDR` | `--master-addr=127.0.0.1` (macOS에서 hostname이 해석되지 않는 문제 회피) | 실행 명령 |
| 소켓 인터페이스 | `NCCL_SOCKET_IFNAME=eth0` | macOS는 `GLOO_SOCKET_IFNAME=lo0` | 환경 변수 |

---

## 트러블슈팅

| 증상 | 원인과 조치 |
|---|---|
| `torchrun` 시작 직후 `DistNetworkError` / hostname 관련 에러 (macOS) | macOS의 hostname이 IPv6 역방향 이름(`...ip6.arpa`)으로 해석되는 문제입니다. `--master-addr=127.0.0.1`과 `GLOO_SOCKET_IFNAME=lo0`을 쓰세요. |
| FSDP에서 `mps` 관련 에러 | device mesh를 자동 생성하게 두면 macOS에서 MPS를 고릅니다. 스크립트는 `init_device_mesh("cpu", ...)`로 명시합니다. 코드를 고쳤다면 이 부분을 확인하세요. |
| `train_hf.py`가 `... only works in distributed training` | `use_cpu=True`가 빠졌는지 확인하세요. |
| zsh에서 `unrecognized arguments` | zsh는 `$VAR`를 공백으로 나누지 않습니다. bash 배열을 쓰거나 인자를 직접 적으세요. 스모크 테스트는 `bash`로 실행하세요. |
| bash 3.2(macOS 기본 `/bin/bash`)에서 `unbound variable` | `set -u` 상태에서 빈 배열을 펼치면 나는 에러입니다. 스크립트는 빈 배열을 쓰지 않도록 작성했습니다. 직접 고쳤다면 확인하세요. |
| 첫 실행이 오래 걸림 / 오프라인에서 실패 | 처음에는 WikiText-103, Alpaca, 토크나이저, tiny 모델을 받습니다(약 1 GB). 이후에는 `HF_HOME` 캐시를 씁니다. |
| 노트북이 매우 느려짐 | 프로세스마다 스레드를 너무 많이 쓰는 경우입니다. `OMP_NUM_THREADS=1` 또는 `2`로 줄이세요. |
| DeepSpeed 설치 실패 | torch를 먼저 설치한 뒤 `DS_BUILD_OPS=0 ... --no-build-isolation`으로 설치하세요. 그래도 안 되면 `SKIP_DEEPSPEED=1`로 나머지만 검증하세요. |

---

## CPU 테스트로 알 수 **없는** 것

- **성능**: tok/s, MFU, GPU 메모리. 반드시 GPU 클러스터에서 측정하세요(결과는 [RESULTS.md](RESULTS.md)).
- **NCCL 동작**: 노드 간 통신, `/dev/shm` 크기, 네트워크 인터페이스 설정. 클러스터에서 `nccl_check.sbatch`로 확인하세요.
- **GPU 메모리 부족(OOM)**: 예를 들어 GPT-2 Large DDP batch 4, 7B 모델 FSDP 로딩 방식 같은 문제는 CPU에서는 드러나지 않습니다.
- **Slurm 연동**: `sbatch`, `srun`, rendezvous. 이 부분은 [03-slurm](03-slurm/README.md)과 각 Lab의 `.sbatch`로 확인합니다.
