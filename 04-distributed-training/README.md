# Lab 1. GPT-2 분산 사전학습 — DDP / FSDP / DeepSpeed

GPT-2 **Large(774M)** 를 **처음부터(from scratch)** WikiText-103으로 학습합니다. `--model-size small|medium|large|xl`로 124M부터 1.56B까지 바꿀 수 있습니다.
같은 모델, 데이터, 하이퍼파라미터로 **3가지 분산 방식 × 2가지 API**를 실행하고 처리량과 메모리를 비교합니다.

| 파일 | 설명 |
|---|---|
| `model.py` | 순수 PyTorch GPT 구현 (attention, MLP, block, weight tying, 크기 프리셋, GPU별 MFU 기준값). native 학습에서 사용 |
| `data.py` | `np.memmap` 기반 토큰 Dataset. native와 HF 양쪽에서 사용 |
| `prepare_data.py` / `.sbatch` | WikiText-103 다운로드와 GPT-2 토크나이저 토큰화 → `train.bin`, `val.bin` |
| `nccl_check.py` / `.sbatch` | 멀티노드 NCCL all-reduce 정확성 및 대역폭 점검 |
| `train_native.py` / `.sbatch` | **native PyTorch** 학습 루프: `--strategy ddp \| fsdp \| deepspeed` |
| `train_hf.py` / `.sbatch` | **HF Trainer**: `--strategy ddp \| fsdp \| deepspeed` |
| `env_dist.sh` | 모든 분산 job의 공통 환경 (MASTER_ADDR, NCCL, HF 오프라인 모드) |
| `configs/` | HF용 `ds_zero2.json`, `ds_zero3.json`, `fsdp.json` |

---

## 1-1. 개념: Slurm에서 PyTorch 분산 학습이 시작되는 과정

```
sbatch train_native.sbatch --strategy fsdp
   │
   ▼  (#SBATCH --nodes=2 --ntasks-per-node=1 --gpus-per-node=4)
slurmctld 가 gpu-[0-1] 할당 → 첫 노드에서 batch 스크립트 실행
   │
   │  env_dist.sh:  MASTER_ADDR=$(hostname -I)   ← 첫 노드 Pod IP (rendezvous 서버)
   ▼
srun  ─────────────── 노드마다 task 1개 ────────────────┐
 gpu-0: torchrun --nnodes=2 --nproc-per-node=4 --rdzv-endpoint=$MASTER_ADDR:29500
 gpu-1: torchrun ...     ← 2개 torchrun 이 c10d rendezvous 로 만나 rank 0~7 배정
   │                                                    │
   ▼ torchrun 이 각 노드에서 4개 프로세스 생성 (RANK, LOCAL_RANK, WORLD_SIZE 환경변수)
 train_native.py × 8 → dist.init_process_group("nccl") → 학습

 노드 수 변경: sbatch --nodes=4 train_native.sbatch ...   (스크립트는 SLURM_NNODES 를 그대로 사용)
```

**왜 `srun`이 직접 8개 프로세스를 띄우지 않고 torchrun을 쓰나요?**
`srun --ntasks-per-node=4`로 직접 띄워도 됩니다(이때는 `SLURM_PROCID`를 `RANK`로 변환해야 합니다).
torchrun을 쓰면 환경 변수 설정, rendezvous, 프로세스 장애 감지를 torchrun이 맡아 주고, **로컬 개발 환경과 똑같은 명령**으로 실행할 수 있습니다.

---

## 1-2. 실습 준비 (로그인 노드에서)

```bash
cd /shared/workshop/04-distributed-training
```

### (1) NCCL 통신 점검 — 학습 전에 꼭 실행하세요

```bash
sbatch nccl_check.sbatch
squeue                                   # 상태 확인
cat nccl-check-<jobid>.out
```

예상 출력:

```
rank= 0 local_rank=0 host=g6-0 gpu=NVIDIA L4
...
rank=15 local_rank=3 host=g6-3 gpu=NVIDIA L4

[correctness] all_reduce sum = 136 (expected 136) -> OK

      size   time(ms)  algbw(GB/s)  busbw(GB/s)
       1MB       ...
    1024MB       ...          ...          ~3-4     ← 노드 간 TCP(40 Gbps ≈ 5 GB/s) 에 근접하면 정상
```

`NCCL INFO ... NET/Socket : Using [0]eth0`이 보이면 노드 간 통신에 Pod의 eth0(VPC 네트워크)을 쓰고 있다는 뜻입니다.

### (2) 데이터 준비 (~5분)

```bash
sbatch prepare_data.sbatch
tail -f prep-wikitext-<jobid>.out
# [train] 1,165,029 rows -> 117,xxx,xxx tokens -> /shared/data/wikitext103/train.bin
```

---

## 1-3. native PyTorch 학습

```bash
sbatch train_native.sbatch --strategy ddp
sbatch train_native.sbatch --strategy fsdp
sbatch train_native.sbatch --strategy deepspeed --zero-stage 2
sbatch train_native.sbatch --strategy deepspeed --zero-stage 3
```

> 💡 job들은 순서대로 대기열에 들어갑니다(노드를 `--exclusive`로 쓰기 때문). 빠르게 비교하고 싶으면 `--max-steps 200`을 붙이세요.

로그 예시 (`gpt2-native-<jobid>.out`):

```
# 실제 로그 (GPT-2 Large, DDP, --max-steps 100, g6.12xlarge × 2)
step     0/100 | loss 11.0358 | lr 3.00e-05 | gnorm 43.73 | 4953 ms/step | 26,462 tok/s | MFU 14.2% | mem 19.2GiB
...
step    90/100 | loss 6.5175 | lr 8.06e-05 | gnorm 0.24 | 4133 ms/step | 31,714 tok/s | MFU 17.1% | mem 20.4GiB
step    99/100 | loss 6.4905 | lr 6.02e-05 | gnorm 0.29 | 3708 ms/step | 35,345 tok/s | MFU 19.0% | mem 20.4GiB
[eval] step 99 | val_loss 6.4591 | val_ppl 638.47
```

| 지표 | 의미 |
|---|---|
| `tok/s` | 전체 GPU(기본 2노드 × 4 = 8장)의 초당 학습 토큰 수 (global) |
| `MFU` | Model FLOPs Utilization. 이론 성능(L4 bf16 ≈ 121 TFLOPS) 대비 실제로 쓴 비율 |
| `mem` | GPU 1장의 최대 메모리 사용량 → **샤딩 효과를 직접 확인** |

### 코드에서 꼭 볼 부분 (`train_native.py`)

| 방식 | 핵심 코드 | 설명 |
|---|---|---|
| DDP | `DDP(model, device_ids=[local_rank])` | backward 중에 gradient bucket 단위로 all-reduce가 계산과 겹쳐 실행됩니다. |
| DDP | `model.no_sync()` | gradient accumulation 중간 step에서는 통신을 생략합니다. |
| FSDP2 | `fully_shard(block, mesh=mesh, mp_policy=mp)` | 블록 단위로 샤딩하고, forward 직전에 all-gather한 뒤 forward가 끝나면 메모리를 해제합니다. |
| FSDP2 | `MixedPrecisionPolicy(param_dtype=bf16, reduce_dtype=fp32)` | 계산은 bf16, gradient 통신은 fp32, master weight는 fp32로 유지합니다. |
| FSDP2 | `model.set_requires_gradient_sync(is_last_micro)` | FSDP2에서 `no_sync`에 해당합니다. |
| DeepSpeed | `deepspeed.initialize(model, optimizer, config)` | engine이 bf16 변환, ZeRO 샤딩, 통신, LR 스케줄을 맡습니다. |
| DeepSpeed | `engine.backward(loss)` / `engine.step()` | accumulation 경계를 engine이 판단합니다. |
| 공통 | `get_model_state_dict(full_state_dict=True)` | DDP와 FSDP 모두 같은 API로 전체 state dict를 모아 저장합니다. |

---

## 1-4. HuggingFace Trainer 학습

```bash
sbatch train_hf.sbatch --strategy ddp --activation-checkpointing   # ⚠ HF DDP 는 이 옵션 없이 OOM (아래 설명)
sbatch train_hf.sbatch --strategy fsdp
sbatch train_hf.sbatch --strategy deepspeed --zero-stage 2
sbatch train_hf.sbatch --strategy deepspeed --zero-stage 3
```

> ⚠ **HF DDP + GPT-2 Large는 `--activation-checkpointing` 없이 OOM이 납니다**(실측). 같은 크기의 모델이라도 HF `GPT2LMHeadModel`과 Trainer는 native 구현보다 메모리를 조금 더 쓰고, DDP는 상태(12.4GB)를 GPU마다 다 들고 있어서 L4 24GB를 넘깁니다.
> activation checkpointing을 켜면 17.2GiB로 줄어들지만 forward를 다시 계산하므로 약 50% 느려집니다(16.5k tok/s). FSDP와 ZeRO는 이 옵션 없이 9GiB 안팎으로 동작합니다.

Trainer는 `TrainingArguments`만 바꾸면 분산 방식이 바뀝니다.

```python
# ddp      : 아무 설정도 하지 않음 (torchrun 환경을 감지해서 자동으로 DDP)
# fsdp     : TrainingArguments(fsdp=True, fsdp_config="configs/fsdp.json")
# deepspeed: TrainingArguments(deepspeed="configs/ds_zero3.json")
```

`configs/fsdp.json`:

```json
{
  "version": 2,                               // FSDP2 (transformers 5.x 기본)
  "auto_wrap_policy": "TRANSFORMER_BASED_WRAP", // 모델의 _no_split_modules(GPT2Block) 단위로 샤딩
  "reshard_after_forward": true,              // true = FULL_SHARD(ZeRO-3), false = SHARD_GRAD_OP(ZeRO-2)
  "state_dict_type": "FULL_STATE_DICT"
}
```

`configs/ds_zero3.json`의 `"auto"` 값은 Trainer가 `TrainingArguments`(batch size, grad clip, bf16 등)로 채웁니다.
`optimizer`와 `scheduler` 블록이 없으므로 Trainer의 torch AdamW와 HF 스케줄러가 사용됩니다.

---

## 1-5. 실습 과제: 결과 비교

모든 job이 끝나면 아래 명령으로 정리합니다.

```bash
for f in gpt2-*.out; do
  echo "== $f  $(grep -m1 -oE 'strategy=[a-z]+( \(ZeRO-[0-9]\))?|strategy=[a-z]+ world_size' $f)"
  grep -E "step +(500|990)/" $f | tail -1           # native
  grep -oE "'tokens_per_sec': [0-9]+|'max_mem_GiB': '[0-9.]+'" $f | tail -2   # HF
done
```

생각해 볼 질문:
1. **DDP와 FSDP 중 무엇이 더 빠른가요? 그 이유는 무엇인가요?** 774M 모델은 L4 한 장에 겨우 들어갑니다. FSDP는 레이어마다 all-gather와 reduce-scatter를 하므로 통신이 약 1.5배 많고, 노드 간이 TCP(실측 busbw 4.25 GB/s)라서 통신 비용이 큽니다. (실측: DDP 31.7k tok/s, FSDP2 23.9k tok/s)
2. **GPU 메모리(`mem`)는 어떻게 달라지나요?** FSDP와 ZeRO-3에서는 파라미터, gradient, optimizer state(774M × 16B = 12.4GB)가 1/8로 줄어듭니다. (실측: DDP 20.4GiB → FSDP2 8.3GiB, ZeRO-3 7.2GiB)
3. **`--batch-size 4`로 늘리면 어떻게 되나요?** DDP는 OOM이 납니다(실제로 확인). FSDP와 ZeRO-3는 메모리 여유가 있으므로 `--batch-size 8 --grad-accum 2`처럼 micro batch를 키우고 accumulation을 줄여서, 통신 횟수 대비 계산량을 늘려 보세요. tok/s와 MFU가 어떻게 변하나요?
4. **`--model-size xl`(1.56B)로 키우면 어떻게 되나요?** DDP는 상태만 25GB라서 시작도 못 합니다. FSDP와 ZeRO-3만 동작합니다.

> 전체 실측 결과와 분석은 [RESULTS.md](../RESULTS.md#1-lab-1--gpt-2-large-774m-사전학습-wikitext-103)에 있습니다.

---

## 트러블슈팅

| 증상 | 조치 |
|---|---|
| `torch.distributed.DistNetworkError: ... timed out` (rendezvous) | 노드 간 29500 포트 통신 문제입니다. `sbatch nccl_check.sbatch`로 먼저 확인하고, `MASTER_ADDR` 출력값이 Pod IP인지 확인하세요. |
| `NCCL error ... unhandled system error` / `Bus error` | `/dev/shm`이 작습니다. `slurm-values.yaml`의 `dshm` 볼륨을 확인하세요. |
| `CUDA out of memory` | `--batch-size`를 줄이고 `--grad-accum`을 늘리세요. HF DDP라면 `--activation-checkpointing`을 붙이세요. 메모리를 많이 줄여야 하면 `--strategy fsdp`나 ZeRO-3로 바꾸세요. |
| 로그에 `NCCL INFO ... Failed to open libnccl-net.so` / `NET/Plugin: No plugin found` | 정상입니다. EFA 등 외부 네트워크 플러그인이 없다는 안내일 뿐이며, NCCL이 내장 Socket(TCP) 전송으로 동작합니다. |
| job 종료 시 `CUDA error: driver shutting down` | 프로세스 그룹을 정리하지 않고 종료할 때 나는 메시지입니다. 스크립트 끝에서 `destroy_process_group()`을 호출하도록 고쳐 두었습니다. 학습 결과에는 영향이 없습니다. |
| HF Hub 관련 오류 (`OfflineModeIsEnabled`) | 학습 job은 `HF_HUB_OFFLINE=1`로 실행됩니다. `prepare_data.sbatch`를 먼저 실행해서 토크나이저를 캐시해야 합니다. |
| job이 `PD (Resources)` 상태로 계속 대기 | 앞선 job이 노드를 점유 중입니다. `squeue`로 확인하고 필요하면 `scancel`하세요. |
