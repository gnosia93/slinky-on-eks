# Lab 2. Qwen2.5-7B LoRA 분산 파인튜닝 — DDP / FSDP / DeepSpeed

사전학습된 **Qwen/Qwen2.5-7B**(base 모델)를 **Alpaca-cleaned(52K 지시어-응답 쌍)** 로 LoRA 파인튜닝해서 지시어를 따르는 모델로 만듭니다.

- **native** (`train_native.py`): PEFT 없이 **LoRA를 직접 구현**하고 DDP, FSDP2, DeepSpeed로 학습합니다. 저장 포맷은 PEFT와 호환됩니다.
- **HF** (`train_hf.py`): **PEFT `LoraConfig`와 `Trainer`** 를 씁니다. 전략은 `TrainingArguments`로 바꿉니다.

| 파일 | 설명 |
|---|---|
| `common.py` | Alpaca 프롬프트 템플릿, SFT collator(동적 padding, label 마스킹), decoder layer 탐색 |
| `prepare_data.py` / `.sbatch` | 모델 가중치 캐시 워밍과 Alpaca 토큰화 → `/shared/data/alpaca-qwen2.5-7b` |
| `train_native.py` / `.sbatch` | `LoRALinear`, `inject_lora()`, 3가지 분산 전략, PEFT 호환 저장 |
| `train_hf.py` / `.sbatch` | `get_peft_model()` + `Trainer` |
| `generate.py` / `.sbatch` | 베이스 모델과 LoRA 모델의 응답 비교 (`disable_adapter()`), `--merge` 옵션 |

---

## 2-1. 개념: LoRA

```
            기존 (Full fine-tuning)                    LoRA
        x ──▶ [ W (d×d) 학습 ] ──▶ y          x ──┬──▶ [ W (d×d) 고정 ❄ ] ──────────┐
                                                  │                                 (+)──▶ y
                                                  └──▶ [A (r×d)] ─▶ [B (d×r)] ─▶ ×α/r ┘
                                                          학습 🔥       학습 🔥 (0 으로 초기화)
```

- `r=16`이면 Qwen2.5-7B(1,544M)에서 학습 파라미터는 약 **18.5M(1.2%)** 입니다.
- Adam 옵티마이저 상태도 LoRA 파라미터에만 생기므로, Full FT 대비 메모리 사용량이 **크게** 줄어듭니다.
- `B=0`으로 초기화하기 때문에 학습을 시작하는 시점의 출력은 원래 모델과 완전히 같습니다.
- 학습이 끝난 뒤 `W' = W + (α/r)·B·A`로 병합하면 추론 비용이 늘지 않습니다(`generate.py --merge`).

**SFT label 마스킹**: 프롬프트 부분은 `-100`으로 가려서 응답 토큰에서만 loss를 계산합니다.

```
input_ids : [Below is an instruction ... ### Response:\n] [The capital of France is Paris.] [EOS]
labels    : [ -100   -100   -100   ...   -100           ] [The capital of France is Paris.] [EOS]
```

### 분산 전략과 LoRA

| 전략 | 베이스 모델 (frozen) | LoRA 파라미터 | 노드 간 통신량 (step당) | 언제 쓰나 |
|---|---|---|---|---|
| DDP | 모든 GPU에 복제 (bf16 7B = **15GB**) | 복제 | LoRA gradient만 all-reduce (**160MB**, fp32 40M) | 모델이 GPU 한 장에 들어갈 때 (L4 24GB에 7B bf16은 빠듯하게 들어감) |
| FSDP2 | 1/8 샤딩 (fp32 로드 → GPU당 ~3.8GB) | 1/8 샤딩 | 레이어마다 **전체 가중치** all-gather (step당 수십 GB) | 모델이 GPU 한 장에 안 들어갈 때 (13B, 70B…) |
| ZeRO-2 | 복제 | optimizer/grad 샤딩 | DDP와 비슷 | DDP와 거의 같음 (LoRA는 optimizer 상태가 작아 이득이 적음) |
| ZeRO-3 | 1/8 샤딩 (bf16) | 샤딩 | FSDP와 비슷 | FSDP와 같은 상황 |

> 💡 LoRA + DDP 조합은 통신량이 아주 작아서, EFA 없이 TCP 네트워크만 있어도 노드를 늘린 만큼 성능이 거의 선형으로 늘어납니다.
> 반면 FSDP와 ZeRO-3는 frozen 가중치까지 매 step all-gather(forward 1회 + backward 1회 × grad accum 횟수)하므로, **모델이 GPU 한 장에 들어가는 한 오히려 손해**입니다.
> 실제 측정 결과(아래 [실측 결과](#실측-결과-g612xlarge--2-l4--8))에서 FSDP는 DDP보다 2.4배 느렸고, 대신 메모리는 35% 적게 썼습니다.

---

## 2-2. 데이터 준비 (~5분)

```bash
cd /shared/workshop/05-lora-finetuning
sbatch prepare_data.sbatch
cat prep-alpaca-<jobid>.out
# [model] Qwen/Qwen2.5-7B cached at /shared/hf_cache/hub/models--Qwen--Qwen2.5-7B/...
# [data] train=50,xxx test=1,0xx avg_len=~200 max_len=512 -> /shared/data/alpaca-qwen2.5-7b
```

## 2-3. native LoRA 학습

```bash
# 주의: 4개를 한꺼번에 sbatch 하면 Slurm 이 GPU 노드 2대를 하나씩 차례로 배정하므로 자동으로 순차 실행됩니다.
#       (각 job 이 노드 2대를 --exclusive 로 사용)
sbatch train_native.sbatch --strategy ddp --max-steps 40         # 빠른 실습: 40 step ≈ 4~5분
sbatch train_native.sbatch --strategy fsdp --max-steps 40
sbatch train_native.sbatch --strategy deepspeed --zero-stage 2 --max-steps 40
sbatch train_native.sbatch --strategy deepspeed --zero-stage 3 --max-steps 40
# --max-steps 를 빼면 1 epoch(≈ 790 step, DDP 기준 약 1시간)
```

```
LoRA injected into 196 Linear layers | trainable 40.37M / total 7656M (0.53%)
step    0/40 | loss 0.9063 | lr 0.00e+00 | 2,4xx tok/s | mem 18.8GiB
step   20/40 | loss 0.92xx | lr 1.13e-04 | 2,5xx tok/s | mem 18.8GiB
[eval] step 20 | val_loss 0.93xx | val_ppl 2.55
step   39/40 | loss 0.95xx | lr 4.03e-07 | 2,497 tok/s | mem 18.8GiB
[eval] step 39 | val_loss 0.9322 | val_ppl 2.54
[save] LoRA adapter (392 tensors) -> /shared/outputs/lora-native/ddp/adapter
# ZeRO-2/3 은 .../lora-native/deepspeed-zero2/adapter, .../deepspeed-zero3/adapter 에 저장됩니다.
```

### 코드에서 꼭 볼 부분 (`train_native.py`)

```python
class LoRALinear(nn.Module):
    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.lora_dropout(x))) * self.scaling
```

| 부분 | 설명 |
|---|---|
| `inject_lora()` | `named_modules()`를 돌면서 `q_proj`, `k_proj`, ... 이름의 `nn.Linear`를 `LoRALinear`로 바꿉니다. |
| freeze → inject 순서 | 전체 `requires_grad=False`로 고정한 뒤 주입하므로 새 LoRA 파라미터만 학습됩니다. |
| FSDP 로드 dtype | FSDP2는 한 샤딩 그룹 안의 파라미터 dtype이 같아야 합니다. 그래서 fp32로 로드하고 `MixedPrecisionPolicy(param_dtype=bf16)`로 계산합니다. |
| `save_adapter()` | 전략마다 LoRA 가중치를 모으는 방법이 다릅니다. FSDP는 `p.full_tensor()`를 쓰고, ZeRO-3는 `empty_partition_cache()`로 prefetch 캐시를 비운 뒤 `GatheredParameters`로 한 번에 모읍니다. 키 이름을 `base_model.model.<경로>.lora_A.weight`로 저장해서 **PEFT 포맷과 호환**됩니다. |

## 2-4. HF PEFT + Trainer

```bash
sbatch train_hf.sbatch --strategy ddp
sbatch train_hf.sbatch --strategy fsdp
sbatch train_hf.sbatch --strategy deepspeed --zero-stage 2
sbatch train_hf.sbatch --strategy deepspeed --zero-stage 3
```

```python
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=[...], task_type="CAUSAL_LM"))
trainer = Trainer(model=model, args=TrainingArguments(..., fsdp=True, fsdp_config="configs/fsdp.json"), ...)
trainer.train(); trainer.save_model(adapter_dir)   # adapter_model.safetensors (~70MB)
```

## 2-5. 추론으로 결과 확인

```bash
sbatch generate.sbatch /shared/outputs/lora-native/ddp/adapter
sbatch generate.sbatch /shared/outputs/lora-hf/ddp/adapter
cat lora-generate-<jobid>.out
```

실제로 돌려 보면 **Qwen2.5-7B base 모델도 Alpaca 형식 지시를 이미 꽤 잘 따릅니다.** 최신 base 모델은 사전학습 데이터에 지시/응답 형식의 글이 많이 들어 있기 때문입니다.
그래서 40 step(약 2,560 샘플) 정도의 짧은 학습으로는 출력이 크게 바뀌지 않고, 문장 표현과 길이가 약간 달라지는 정도입니다. 아래는 실제 출력 예시입니다.

```
### Instruction: Summarize the following text in one sentence.
### Input: Slurm is an open source, fault-tolerant, ... Kubernetes is an open source system ...
--- [BASE] ---
Slurm and Kubernetes are open source systems for managing and automating containerized applications in large and
small Linux clusters, with Slurm focusing on job scheduling and fault tolerance, while Kubernetes handles deployment, ...
--- [LoRA] ---
Slurm and Kubernetes are open source systems for managing and automating the deployment, scaling, and management of
applications on Linux clusters.
```

> 💡 차이를 더 분명하게 보고 싶다면 (1) `--max-steps` 없이 1 epoch를 학습하거나, (2) 말투나 출력 형식(예: 항상 JSON으로 답하기, 항상 한국어로 답하기)을 바꾸는 데이터셋으로 학습해 보세요. LoRA는 "새 지식"보다 "형식과 스타일"을 바꾸는 데 특히 효과적입니다.

## 실측 결과 (g6.12xlarge × 2, L4 × 8)

Qwen2.5-7B, LoRA r=16(7개 projection), micro batch 4 × accum 2 × 8 GPU, 40 step 기준입니다. 전체 표와 분석은 [RESULTS.md](../RESULTS.md#2-lab-2--qwen25-7b-lora-alpaca-cleaned)를 참고하세요.

| 방식 | native tok/s | native mem | HF samples/s | val loss |
|---|---:|---:|---:|---:|
| DDP | 2,497 | 18.8 GiB | 10.0 | 0.932 |
| FSDP2 | 1,049 | 12.1 GiB | 3.8 | 0.932 |
| ZeRO-2 | **2,669** | 18.2 GiB | **11.0** | 0.932 |
| ZeRO-3 | 704 | 14.4 GiB | 2.7 | 0.933 |

> **결론**: 모델이 GPU 한 장에 들어가는 LoRA라면 **DDP나 ZeRO-2**를 쓰세요. FSDP와 ZeRO-3는 frozen 가중치까지 매번 all-gather하므로 TCP 네트워크에서 2.4~3.6배 느립니다. 대신 메모리를 4~7GiB 아끼므로, GPU 한 장에 안 들어가는 큰 모델(14B 이상)에서는 이 둘이 유일한 선택지입니다.

## 2-6. 실습 과제

1. DDP, FSDP, ZeRO-2, ZeRO-3의 **tok/s와 mem**을 표로 정리하고, 위 "분산 전략과 LoRA" 표의 예측과 맞는지 확인해 보세요.
2. `--lora-r 64 --lora-alpha 128`로 rank를 키우면 val_loss와 학습 파라미터 수가 어떻게 바뀌나요?
3. `--target-modules q_proj,v_proj`(원 논문 설정)만 쓰면 결과가 어떻게 달라지나요?
4. `--no-activation-checkpointing`을 주면 메모리와 속도가 어떻게 바뀌나요?
5. (도전) `prepare_data.sbatch --model-id Qwen/Qwen2.5-14B --out-dir /shared/data/alpaca-qwen2.5-14b`로 14B 모델을 준비하고 `--model-id Qwen/Qwen2.5-14B --data-dir /shared/data/alpaca-qwen2.5-14b`를 붙여 DDP와 FSDP로 각각 학습해 보세요. bf16 14B는 약 29GB라 L4(24GB) 한 장에 올라가지 않으므로 DDP는 OOM이 나고, **FSDP나 ZeRO-3만 동작합니다**. FSDP가 꼭 필요한 상황을 직접 확인할 수 있습니다. (이 과제는 워크샵 검증 때 실행하지 않았습니다.)
