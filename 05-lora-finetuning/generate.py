"""
generate.py - 학습한 LoRA 어댑터를 불러와 "베이스 모델 vs LoRA 모델" 응답을 비교

native(train_native.py)와 HF(train_hf.py) 가 저장한 어댑터 모두 PEFT 포맷이므로
같은 코드로 로딩됩니다.

예)
  srun -N1 --gpus=1 python generate.py --adapter /shared/outputs/lora-native/ddp/adapter
  srun -N1 --gpus=1 python generate.py --adapter /shared/outputs/lora-hf/fsdp/adapter --merge
"""

import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import format_prompt

DEFAULT_PROMPTS = [
    ("Give three tips for staying healthy.", ""),
    ("Summarize the following text in one sentence.",
     "Slurm is an open source, fault-tolerant, and highly scalable cluster management and job scheduling "
     "system for large and small Linux clusters. Kubernetes is an open source system for automating "
     "deployment, scaling, and management of containerized applications."),
    ("Write a Python function that checks whether a number is prime.", ""),
    ("다음 문장을 영어로 번역하세요.", "분산 학습은 여러 GPU를 사용해 모델을 더 빠르게 학습시키는 방법입니다."),
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen2.5-7B")
    p.add_argument("--adapter", required=True, help="adapter_config.json 이 있는 디렉터리")
    p.add_argument("--max-new-tokens", type=int, default=200)
    p.add_argument("--merge", action="store_true", help="W + BA 로 병합 후 생성 (추론 속도 = 원본 모델과 동일)")
    p.add_argument("--no-compare", action="store_true", help="베이스 모델 출력 비교 생략")
    return p.parse_args()


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens):
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,  # greedy -> 결과 재현 가능
        pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
        eos_token_id=tok.eos_token_id,
    )
    # 프롬프트 부분을 잘라내고 새로 생성된 토큰만 디코딩
    return tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def main():
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    tok = AutoTokenizer.from_pretrained(args.model_id)
    base = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=dtype).to(device)
    # 베이스 모델 위에 LoRA 어댑터를 얹음 (베이스 가중치는 그대로, lora_A/B 만 추가 로드)
    model = PeftModel.from_pretrained(base, args.adapter).eval()
    if args.merge:
        model = model.merge_and_unload()  # W' = W + (alpha/r) * B @ A

    for instruction, inp in DEFAULT_PROMPTS:
        prompt = format_prompt(instruction, inp)
        print("=" * 100)
        print(f"### Instruction: {instruction}" + (f"\n### Input: {inp}" if inp else ""))
        if not args.no_compare and not args.merge:
            # disable_adapter(): LoRA 경로를 잠시 끄고 순수 베이스 모델로 생성
            with model.disable_adapter():
                print(f"\n--- [BASE] ---\n{generate(model, tok, prompt, args.max_new_tokens)}")
        print(f"\n--- [LoRA] ---\n{generate(model, tok, prompt, args.max_new_tokens)}")
    print("=" * 100)


if __name__ == "__main__":
    main()
