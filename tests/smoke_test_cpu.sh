#!/usr/bin/env bash
# =============================================================================
# tests/smoke_test_cpu.sh - GPU 없이 (노트북/CPU) 학습 스크립트를 빠르게 검증
#
# - 아주 작은 모델 / 작은 데이터로 torchrun 2 프로세스(gloo 백엔드)를 띄워
#   각 전략(ddp, fsdp, deepspeed)이 "에러 없이 한 바퀴 도는지"만 확인합니다.
# - 실제 성능/정확도 검증이 아닙니다. 코드 수정 후 클러스터에 올리기 전 sanity check 용.
# - DeepSpeed 는 DS_ACCELERATOR=cpu 로 CPU 에서 실행합니다 (ZeRO-2, ZeRO-3 둘 다 확인).
#   SKIP_DEEPSPEED=1 로 끌 수 있습니다.
#
# 사용법:
#   python -m venv .venv && source .venv/bin/activate
#   pip install -r 02-container-image/requirements.txt
#   bash tests/smoke_test_cpu.sh            # 전체
#   bash tests/smoke_test_cpu.sh lab1       # 분산 사전학습만
#   bash tests/smoke_test_cpu.sh lab2       # LoRA 만
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORK="${WORK:-/tmp/slurm-eks-smoke}"
mkdir -p "$WORK"
export HF_HOME="${HF_HOME:-$WORK/hf}"
export OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false
export DS_ACCELERATOR="${DS_ACCELERATOR:-cpu}"
# macOS 에서 hostname 해석 문제를 피하기 위해 loopback 사용
if [[ "$(uname)" == "Darwin" ]]; then export GLOO_SOCKET_IFNAME=lo0; fi

TORCHRUN=(torchrun --nproc-per-node=2 --master-addr=127.0.0.1 --master-port=29533)
# "전략:ZeRO stage" 형식. ddp/fsdp 의 stage 값은 무시됨
STRATEGIES=(ddp:2 fsdp:2)
[[ "${SKIP_DEEPSPEED:-0}" != "1" ]] && STRATEGIES+=(deepspeed:2 deepspeed:3)
WHAT="${1:-all}"

pass() { echo -e "\033[32m[PASS]\033[0m $*"; }
fail() { echo -e "\033[31m[FAIL]\033[0m $*"; exit 1; }

# -----------------------------------------------------------------------------
# Lab 1: 분산 사전학습 (GPT-2)
# -----------------------------------------------------------------------------
if [[ "$WHAT" == "all" || "$WHAT" == "lab1" ]]; then
  cd "$ROOT/04-distributed-training"
  python prepare_data.py --out-dir "$WORK/data/wt" --max-samples 20000 --num-proc 2 >/dev/null 2>&1 \
    || fail "lab1 prepare_data"
  pass "lab1 prepare_data"

  SMALL=(--data-dir "$WORK/data/wt" --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128
         --batch-size 4 --grad-accum 2 --max-steps 8 --warmup-steps 2 --log-interval 4
         --eval-interval 4 --num-workers 0 --save)
  for entry in "${STRATEGIES[@]}"; do
    s="${entry%%:*}"; z="${entry##*:}"
    s_tag="$s"; [[ "$s" == deepspeed ]] && s_tag="${s}-zero$z"
    s_log="$s_tag"
    "${TORCHRUN[@]}" train_native.py --strategy "$s" --zero-stage "$z" "${SMALL[@]}" --eval-iters 2 \
      --out-dir "$WORK/out/lab1-native" > "$WORK/lab1-native-$s_log.log" 2>&1 \
      || { tail -40 "$WORK/lab1-native-$s_log.log"; fail "lab1 native $s_tag"; }
    grep -E "step +7/|val_loss" "$WORK/lab1-native-$s_log.log" | tail -2
    pass "lab1 native $s_tag"

    "${TORCHRUN[@]}" train_hf.py --strategy "$s" --zero-stage "$z" "${SMALL[@]}" --max-eval-samples 16 \
      --out-dir "$WORK/out/lab1-hf" > "$WORK/lab1-hf-$s_log.log" 2>&1 \
      || { tail -40 "$WORK/lab1-hf-$s_log.log"; fail "lab1 hf $s_tag"; }
    grep -E "final eval" "$WORK/lab1-hf-$s_log.log" | tail -1
    pass "lab1 hf $s_tag"
  done

  # 모델 병렬 (train_parallel.py): 4 프로세스로 2D mesh 를 만듦
  #   tp: (dp=2, tp=2)  /  pp: (pp=2, dp=2)
  # --save 는 train_parallel.py 에 없으므로 별도 인자 목록 사용
  TORCHRUN4=(torchrun --nproc-per-node=4 --master-addr=127.0.0.1 --master-port=29534)
  PAR=(--data-dir "$WORK/data/wt" --n-layer 2 --n-head 2 --n-embd 64 --seq-len 128
       --batch-size 4 --grad-accum 2 --max-steps 8 --warmup-steps 2 --log-interval 4
       --eval-interval 4 --eval-iters 2 --num-workers 0)
  for par in "tp --tp-size 2" "pp --pp-size 2 --n-microbatches 2 --pp-schedule 1f1b" \
             "pp --pp-size 2 --n-microbatches 2 --pp-schedule gpipe"; do
    tag=$(echo "$par" | awk '{print $1 ($NF ~ /1f1b|gpipe/ ? "-" $NF : "")}')
    # shellcheck disable=SC2086  # $par 는 의도적으로 단어 분리
    "${TORCHRUN4[@]}" train_parallel.py --strategy $par "${PAR[@]}" \
      > "$WORK/lab1-parallel-$tag.log" 2>&1 \
      || { tail -40 "$WORK/lab1-parallel-$tag.log"; fail "lab1 parallel $tag"; }
    grep -E "step +7/|val_loss" "$WORK/lab1-parallel-$tag.log" | tail -2
    pass "lab1 parallel $tag"
  done
fi

# -----------------------------------------------------------------------------
# Lab 2: LoRA 파인튜닝 (작은 랜덤 Qwen2 모델 사용)
# -----------------------------------------------------------------------------
if [[ "$WHAT" == "all" || "$WHAT" == "lab2" ]]; then
  cd "$ROOT/05-lora-finetuning"
  TINY="${TINY_MODEL:-trl-internal-testing/tiny-Qwen2ForCausalLM-2.5}"
  python prepare_data.py --model-id "$TINY" --out-dir "$WORK/data/alpaca" --max-samples 400 \
    --max-len 128 --num-proc 2 >/dev/null 2>&1 || fail "lab2 prepare_data"
  pass "lab2 prepare_data"

  SMALL=(--model-id "$TINY" --data-dir "$WORK/data/alpaca" --batch-size 4 --grad-accum 2
         --max-steps 6 --warmup-steps 1 --log-interval 2 --eval-interval 3 --num-workers 0)
  for entry in "${STRATEGIES[@]}"; do
    s="${entry%%:*}"; z="${entry##*:}"
    s_tag="$s"; [[ "$s" == deepspeed ]] && s_tag="${s}-zero$z"
    s_log="$s_tag"
    "${TORCHRUN[@]}" train_native.py --strategy "$s" --zero-stage "$z" "${SMALL[@]}" \
      --out-dir "$WORK/out/lab2-native" > "$WORK/lab2-native-$s_log.log" 2>&1 \
      || { tail -40 "$WORK/lab2-native-$s_log.log"; fail "lab2 native $s_tag"; }
    grep -E "\[save\]|val_loss" "$WORK/lab2-native-$s_log.log" | tail -2
    pass "lab2 native $s_tag"

    "${TORCHRUN[@]}" train_hf.py --strategy "$s" --zero-stage "$z" "${SMALL[@]}" \
      --out-dir "$WORK/out/lab2-hf" > "$WORK/lab2-hf-$s_log.log" 2>&1 \
      || { tail -40 "$WORK/lab2-hf-$s_log.log"; fail "lab2 hf $s_tag"; }
    grep -E "\[save\]|final eval" "$WORK/lab2-hf-$s_log.log" | tail -2
    pass "lab2 hf $s_tag"
  done

  # native 가 저장한 어댑터가 PEFT 포맷과 호환되는지 generate.py 로 로딩 확인
  python generate.py --model-id "$TINY" --adapter "$WORK/out/lab2-native/ddp/adapter" \
    --max-new-tokens 8 > "$WORK/lab2-generate.log" 2>&1 \
    || { tail -40 "$WORK/lab2-generate.log"; fail "lab2 generate (native adapter)"; }
  pass "lab2 generate (native adapter -> PEFT 로딩)"
  python generate.py --model-id "$TINY" --adapter "$WORK/out/lab2-hf/ddp/adapter" \
    --max-new-tokens 8 >> "$WORK/lab2-generate.log" 2>&1 \
    || { tail -40 "$WORK/lab2-generate.log"; fail "lab2 generate (hf adapter)"; }
  pass "lab2 generate (hf adapter)"
  # ZeRO-3 는 파라미터가 샤딩되어 있어 저장 경로가 다르므로 별도로 로딩 확인
  if [[ "${SKIP_DEEPSPEED:-0}" != "1" ]]; then
    python generate.py --model-id "$TINY" --adapter "$WORK/out/lab2-native/deepspeed-zero3/adapter" \
      --max-new-tokens 8 --no-compare >> "$WORK/lab2-generate.log" 2>&1 \
      || { tail -40 "$WORK/lab2-generate.log"; fail "lab2 generate (native zero3 adapter)"; }
    pass "lab2 generate (native ZeRO-3 adapter)"
  fi
fi

echo "모든 스모크 테스트 통과. 로그: $WORK/*.log"
