# 실제 클러스터 테스트 결과

검증 일자: 2026-12-17 / 리전: ap-northeast-2 (서울)

## 테스트 환경

| 항목 | 값 |
|---|---|
| GPU 노드 | **g6.12xlarge × 2** (NVIDIA L4 24GB × 4장/노드 = **8 GPU**), 같은 AZ (ap-northeast-2a) |
| 시스템 노드 | m6i.2xlarge × 2 |
| GPU 드라이버 / CUDA | 580.196.11 / torch 2.15.0+cu132 |
| 노드 간 네트워크 | VPC CNI Pod 네트워크(eth0), NCCL Socket(TCP), EFA 미사용 |
| Slurm | Slinky slurm-operator v1.3.0, Slurm 26.05, 파티션 `gpu` (노드 2대, `gpu:4`) |
| 스토리지 | EFS (Elastic throughput) `/shared` |

> 처리량은 실행 시점, AZ, 노드 배치에 따라 ±10% 정도 달라질 수 있습니다. 아래 수치는 각 조합을 **순차로 한 번씩** 실행한 결과입니다.

---

## 0. NCCL 통신 점검 (`nccl_check.sbatch`, 2노드 × 4 GPU)

```
[correctness] all_reduce sum = 36 (expected 36) -> OK

      size   time(ms)  algbw(GB/s)  busbw(GB/s)
       1MB       1.89         0.55         0.97
       8MB       4.49         1.87         3.27
      64MB      28.56         2.35         4.11
     256MB     111.03         2.42         4.23
    1024MB     441.80         2.43         4.25
```

- `NET/Socket : Using [0]eth0`: Pod의 VPC 인터페이스로 노드 간 TCP 통신을 합니다.
- busbw **4.25 GB/s ≈ 34 Gbps**는 g6.12xlarge 네트워크 40 Gbps의 약 85%입니다. 이 값이 노드 간 통신의 상한이고, 모든 분산 방식의 성능 차이는 여기서 나옵니다.

---

## 1. Lab 1 — GPT-2 Large (774M) 사전학습, WikiText-103

조건: global batch 131,072 토큰/step (micro batch 2 × grad accum 8 × seq 1024 × 8 GPU), bf16, 100 step, lr 6e-4 cosine.

| API | 방식 | ms/step | tokens/s | DDP 대비 | GPU 메모리 (max) | val loss @100 |
|---|---|---:|---:|---:|---:|---:|
| native | **DDP** | 4,130 | **31,700** | 1.00× | 20.4 GiB | 6.459 |
| native | **FSDP2** (full shard) | 5,490 | 23,900 | 0.75× | 8.3 GiB | 6.395 |
| native | **DeepSpeed ZeRO-2** | 6,760 | 19,400 | 0.61× | **6.9 GiB** | 6.516 |
| native | **DeepSpeed ZeRO-3** | 5,350 | 24,500 | 0.77× | 7.2 GiB | 6.476 |
| HF Trainer | DDP | — | **OOM** | — | > 22 GiB | — |
| HF Trainer | DDP + activation checkpointing | 7,950 | 16,500 | 0.52× | 17.2 GiB | 6.358 * |
| HF Trainer | FSDP2 | 5,630 | 23,300 | 0.73× | 8.7 GiB | 6.322 * |
| HF Trainer | DeepSpeed ZeRO-2 | 7,160 | 18,300 | 0.58× | 8.8 GiB | 6.410 * |
| HF Trainer | DeepSpeed ZeRO-3 | 5,950 | 22,000 | 0.69× | 9.1 GiB | 6.309 * |

\* HF는 검증 셋 앞 160개 시퀀스, native는 rank당 20 batch(320개 시퀀스)로 평가해서 val loss를 직접 비교할 수는 없습니다. 100 step은 동작 검증용이라 수렴을 비교하기에는 짧습니다.

### 관찰

1. **DDP가 가장 빠르지만 메모리 한계에 가깝습니다.** fp32 파라미터+gradient+Adam(774M × 16B = 12.4GB)을 GPU마다 들고 있어서 20.4GiB를 씁니다. micro batch 4에서는 native DDP도 **OOM**이 납니다(실제로 확인). 그래서 기본값을 batch 2 × accum 8로 정했습니다.
2. **FSDP2와 ZeRO-3는 메모리를 약 60% 줄이는 대신 처리량이 약 25% 떨어집니다.** 레이어마다 파라미터 all-gather(forward와 backward 각 1회)와 gradient reduce-scatter가 필요해서, 노드 간 34 Gbps TCP에서는 통신이 병목이 됩니다. NVLink나 EFA가 있는 환경(p4d, p5)에서는 이 차이가 크게 줄어듭니다.
3. **ZeRO-2가 ZeRO-3보다 느렸습니다.** gradient accumulation 중에 DDP와 FSDP는 마지막 micro-batch에서만 gradient를 동기화합니다(`no_sync`, `set_requires_gradient_sync`). 반면 ZeRO-2/3는 gradient를 샤딩해서 보관하므로 **micro-batch마다 reduce-scatter**를 합니다(이 설정에서는 step당 8회). 이 환경에서는 ZeRO-3의 prefetch와 통신 겹치기가 더 잘 동작해서 ZeRO-3가 더 빨랐습니다. accumulation 횟수를 줄이고 micro batch를 키우면(샤딩 덕분에 메모리 여유가 있음) ZeRO 계열이 유리해집니다. 실습 과제로 남겨 둡니다.
4. **HF Trainer는 native보다 메모리를 조금 더 씁니다.** 같은 크기의 `GPT2LMHeadModel`인데 HF DDP는 22GB를 넘겨 OOM이 났습니다. `--activation-checkpointing`으로 해결되지만 재계산 때문에 약 50% 느려집니다. 큰 모델일수록 DDP 대신 FSDP/ZeRO를 쓰는 이유가 여기 있습니다.
5. **같은 seed라면 native DDP와 FSDP의 초기 loss가 같습니다**(step 0: 11.0358). 샤딩해도 수학적으로 같은 계산을 한다는 정합성 확인입니다.

---

## 1-B. Lab 1 추가 — 모델 병렬 (Tensor Parallel / Pipeline Parallel)

`train_parallel.py`, 위 1번과 같은 모델·데이터·global batch(131,072 토큰/step)·`--warmup-steps 20`, 100 step. 클러스터를 다시 만들어 측정했습니다(NCCL busbw 4.26 GB/s로 1번과 같은 환경).

| 방식 | GPU 배치 | ms/step | tokens/s | DDP 대비 | GPU 메모리 (max) | val loss @100 |
|---|---|---:|---:|---:|---:|---:|
| (1번) native DDP | DP 8 | 4,130 | 31,700 | 1.00× | 20.4 GiB | 6.459 |
| (1번) native FSDP2 | FSDP 8 | 5,490 | 23,900 | 0.75× | 8.3 GiB | 6.395 |
| **TP × FSDP2** | 노드 안 TP 4, 노드 간 FSDP 2 | 16,460 | 7,960 | 0.25× | **7.6 GiB** | 6.453 |
| **PP 1F1B × DP** | 노드 간 2 stage, 노드 안 DP 4 | 3,550 | **36,900** | **1.16×** | 14.9 GiB | 6.335 |
| PP GPipe × DP | 〃 | — | **OOM** (stage 1) | — | > 22 GiB | — |
| PP GPipe × DP + activation checkpointing | 〃 | 4,390 | 29,800 | 0.94× | 20.4 GiB | 6.361 |

- step 0 loss는 모두 **11.0358**로 1번의 DDP/FSDP와 같습니다(같은 seed로 같은 초기 모델을 쪼갰다는 정합성 확인).
- `mem`은 모든 GPU 중 최댓값입니다. PP는 stage마다 다르며, 마지막 stage가 lm_head 출력(logits) 때문에 더 많이 씁니다.

### 관찰

1. **이 하드웨어에서는 PP 1F1B가 가장 빠릅니다(DDP보다 16% 빠름).** 노드 사이(TCP 34 Gbps)에는 stage 경계의 activation(micro-batch당 수 MB)만 오가고, gradient 평균은 노드 안 PCIe에서만 합니다. DDP와 FSDP는 774M 전체의 gradient(와 FSDP는 파라미터까지)를 노드 사이로 주고받습니다. **노드 간 네트워크가 느릴수록 PP가 유리합니다.**
2. **TP는 DDP의 1/4 속도입니다.** 블록마다 activation 전체를 all-reduce(forward 2회, backward 2회)하는데, L4에는 NVLink가 없어 노드 안에서도 PCIe로 통신합니다. 메모리는 가장 적게 쓰므로 "느리지만 가장 큰 모델이 들어가는" 방식입니다. NVLink(p4d, p5 등)가 있으면 상황이 완전히 달라집니다.
3. **GPipe는 OOM, 1F1B는 정상 동작.** GPipe는 16개 micro-batch의 forward를 모두 끝낸 뒤 backward를 하므로 activation 16개분을 보관합니다. 1F1B는 forward와 backward를 번갈아 해서 최대 2개분(stage 수)만 보관합니다. 스케줄만 바꿔서 메모리가 22GB 초과에서 14.9GB로 줄었습니다.
4. **PP의 남은 비효율**: pipeline bubble(이론상 (2-1)/(16+2-1) ≈ 6%)과 stage 간 불균형(마지막 stage의 lm_head)입니다. 블록을 앞 stage에 더 주거나 micro-batch를 늘리면 더 빨라질 수 있습니다.
5. 같은 PP 1F1B를 두 번 실행했을 때 val loss가 6.344와 6.335였습니다. 100 step에서 ±0.01 정도는 실행마다 달라지는 범위입니다.

---

## 2. Lab 2 — Qwen2.5-7B LoRA, Alpaca-cleaned

조건: LoRA r=16, α=32, 7개 projection 전체(q,k,v,o,gate,up,down) → 학습 파라미터 **40.4M / 7,656M (0.53%)**.
micro batch 4 × grad accum 2 × 8 GPU = 64 시퀀스/step, max_len 512, activation checkpointing, 40 step.

HF Trainer는 tok/s를 직접 출력하지 않으므로 **samples/s**로 비교합니다. native는 `tok/s ÷ 평균 샘플 길이(187 토큰)`로 환산했습니다(근사값). HF의 `train_runtime`에는 중간 eval(step 20) 시간도 들어 있어서 HF 수치는 실제보다 약간 낮게 나옵니다.

| API | 방식 | tokens/s | samples/s | DDP 대비 | GPU 메모리 (max) | val loss @40 | 어댑터 저장 |
|---|---|---:|---:|---:|---:|---:|---|
| native | **DDP** | 2,497 | 13.4 | 1.00× | 18.8 GiB | 0.9322 | ✅ `ddp/` |
| native | **FSDP2** | 1,049 | 5.6 | 0.42× | **12.1 GiB** | 0.9322 | ✅ `fsdp/` |
| native | **DeepSpeed ZeRO-2** | **2,669** | **14.3** | **1.07×** | 18.2 GiB | 0.9324 | ✅ `deepspeed-zero2/` |
| native | **DeepSpeed ZeRO-3** | 704 | 3.8 | 0.28× | 14.4 GiB | 0.9326 | ✅ `deepspeed-zero3/` (수정 후, 아래 #10) |
| HF Trainer + PEFT | DDP | — | 10.0 | 1.00× | — | 0.9309 * | ✅ |
| HF Trainer + PEFT | FSDP2 | — | 3.8 | 0.38× | — | 0.9307 * | ✅ |
| HF Trainer + PEFT | DeepSpeed ZeRO-2 | — | **11.0** | **1.10×** | — | 0.9310 * | ✅ |
| HF Trainer + PEFT | DeepSpeed ZeRO-3 | — | 2.7 | 0.27× | — | 0.9311 * | ✅ |

\* HF는 `Trainer.evaluate()`로 검증 셋 앞부분을, native는 rank당 고정 개수 batch를 평가하므로 val loss를 정확히 같은 조건으로 비교할 수는 없습니다. 학습 전 loss(step 0)는 native 전략 4개 모두 0.906으로 같습니다.
HF는 GPU 메모리를 출력하지 않아 측정하지 않았습니다.

### 관찰

1. **LoRA에서는 DDP와 ZeRO-2가 압도적으로 빠릅니다.** frozen 7B 가중치(bf16 15GB)를 GPU마다 그대로 두고, 노드 간에는 LoRA gradient(40M × fp32 = 160MB)만 주고받기 때문입니다. ZeRO-2는 LoRA optimizer 상태(Adam 2개 × 160MB)까지 나눠 가지므로 DDP보다 메모리를 0.6GiB 덜 쓰고, 이번 측정에서는 오히려 7~10% 빨랐습니다.
2. **FSDP2와 ZeRO-3는 2.4~3.6배 느립니다.** frozen 가중치까지 샤딩했기 때문에 **매 micro-batch마다 7B 전체를 all-gather**해야 합니다(forward 1회 + activation checkpointing 재계산 + backward). 34 Gbps TCP에서 15GB를 여러 번 주고받는 비용이 계산 시간보다 훨씬 큽니다.
3. **그 대가로 메모리를 줄입니다.** FSDP2는 12.1GiB, ZeRO-3는 14.4GiB로 DDP(18.8GiB)보다 4~7GiB 적습니다. 7B는 L4 24GB에 DDP로도 들어가므로 이번에는 FSDP가 필요 없었습니다. **14B 이상(bf16 29GB 이상)처럼 GPU 한 장에 안 들어가는 모델**이 FSDP/ZeRO-3가 필요한 경우입니다.
4. **이 환경에서는 FSDP2가 ZeRO-3보다 1.5배 빨랐습니다.** LoRA를 주입하면 작은 파라미터(lora_A, lora_B)가 392개 생기는데, FSDP2는 레이어 단위로 한 번에 all-gather하는 반면 ZeRO-3는 파라미터 단위로 fetch/prefetch를 관리하기 때문으로 보입니다. `stage3_prefetch_bucket_size`와 `stage3_param_persistence_threshold`를 조정하면 차이가 줄어들 수 있습니다(실습 과제).
5. **같은 데이터와 seed라면 전략과 무관하게 loss 곡선이 거의 같습니다**(val 0.9322~0.9326). 분산 방식은 "어떻게 나눠서 계산하느냐"만 바꾸고 결과는 바꾸지 않습니다.
6. **추론 확인 (`generate.sbatch`)**: native와 HF 어댑터 모두 PEFT `PeftModel.from_pretrained()`로 정상 로딩됐습니다. 다만 Qwen2.5-7B base 모델도 Alpaca 형식 지시를 이미 잘 따라서 40 step 학습 후의 출력 차이는 작습니다(요약이 더 간결해지는 정도). 자세한 출력은 [05-lora-finetuning/README.md](05-lora-finetuning/README.md#2-5-추론으로-결과-확인)를 참고하세요.

---

## 3. 테스트 중 발견하고 고친 문제

| # | 증상 | 원인 | 조치 |
|---|---|---|---|
| 1 | 클러스터가 승인한 리전이 아닌 us-east-1에 생성되기 시작함 | 셸에 `AWS_REGION=us-east-1`이 설정돼 있었고, `env.sh`가 `${AWS_REGION:-...}`로 그 값을 이어받음 | 즉시 중단하고 삭제. `env.sh`는 `WORKSHOP_REGION`(기본 ap-northeast-2)만 사용하도록 변경 |
| 2 | CodeBuild 첫 빌드가 `CLIENT_ERROR`로 실패 | 새로 붙인 IAM 정책이 전파되기 전에 빌드 시작 | 정책 적용 후 20초 대기 추가 |
| 3 | g6e.12xlarge 노드그룹이 계속 `CREATING` | ap-northeast-2a `InsufficientInstanceCapacity` (재고 부족) | g6.12xlarge로 복귀. 문서에 재고 확인 방법과 ODCR/Capacity Blocks 안내 추가 |
| 4 | `helm upgrade` 실패: `cannot change ClusterName after deployment` | Slurm `clusterName`은 배포 후 변경 불가 | 재설치. values에 주석 추가 |
| 5 | GPT-2 Large DDP OOM (micro batch 4) | DDP 상태 12.4GB + activation > 22GB | 기본값을 batch 2 × accum 8로 변경, `expandable_segments` 활성화 |
| 6 | HF DDP OOM | HF 모델과 Trainer의 추가 메모리 | `--activation-checkpointing` 옵션 추가, 문서화 |
| 7 | HF job 종료 시 `CUDA error: driver shutting down` 로그 | `destroy_process_group()` 미호출 | `cleanup_distributed()` 추가 (job 결과는 원래도 정상 완료) |
| 8 | Qwen2.5 job 전부 실패: `kernels-community/rotary ... offline mode` | transformers 5.x가 `kernels` 패키지가 있으면 RoPE를 Hub 커널로 바꾸려 하는데, 학습 job은 오프라인 모드 | `USE_HUB_KERNELS=0` (env_dist.sh, generate.sbatch, Dockerfile) |
| 9 | 7B native FSDP OOM | fp32 7B(30GB)를 `model.to(device)`로 GPU에 통째로 올린 뒤 샤딩 | GPU로 옮기지 않고 레이어별로 fp32 변환 후 `fully_shard()` (레이어 단위로 GPU 이동과 샤딩) |
| 10 | 7B native ZeRO-3: 학습은 끝났지만 어댑터 저장 중 `AssertionError: Cannot partition a param in flight` | 직전 eval의 prefetch로 `INFLIGHT` 상태인 파라미터가 남은 상태에서 파라미터마다 `GatheredParameters`를 호출 | `engine.empty_partition_cache()` 호출 후 LoRA 파라미터 전체를 한 번에 gather. ZeRO-2와 ZeRO-3 저장 경로가 겹치던 문제도 `deepspeed-zero{2,3}/`로 분리 |
| 11 | PP 로그의 GPU 메모리가 stage 0 값만 표시됨 (11.7GiB, 실제 최대는 14.9GiB) | `log0`가 rank 0의 메모리만 출력. PP는 stage마다 사용량이 다름 | 로깅 시 `all_reduce(MAX)`로 모든 GPU의 최댓값을 출력하도록 수정 |
| 12 | PP GPipe OOM | GPipe는 micro-batch 16개의 activation을 모두 보관 | 기본 스케줄을 1F1B로 두고, 문서에 OOM과 `--activation-checkpointing` 해결법을 기록 |
