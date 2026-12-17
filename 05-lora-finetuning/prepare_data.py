"""
prepare_data.py - Alpaca 데이터셋을 SFT 형식으로 토큰화 + 베이스 모델 가중치를 미리 다운로드

하는 일
  1) 베이스 모델(기본 Qwen/Qwen2.5-7B) 을 HF_HOME 캐시(/shared/hf_cache)에 다운로드
     -> 학습 시 8개 프로세스가 동시에 Hub 에서 받지 않도록 "캐시 워밍"
  2) yahma/alpaca-cleaned (약 5.2만 건) 를 프롬프트 + 응답 형식으로 토큰화
     - labels 의 프롬프트 부분은 -100 으로 마스킹
  3) train / test 로 분할하여 datasets.save_to_disk 로 /shared/data/alpaca-<model> 에 저장

실행: sbatch prepare_data.sbatch
"""

import argparse
import os

from datasets import load_dataset
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from common import IGNORE_INDEX, format_prompt


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", default="Qwen/Qwen2.5-7B")
    p.add_argument("--dataset", default="yahma/alpaca-cleaned")
    p.add_argument("--out-dir", default="/shared/data/alpaca-qwen2.5-7b")
    p.add_argument("--max-len", type=int, default=512, help="샘플 최대 토큰 길이 (초과분은 잘림)")
    p.add_argument("--test-size", type=float, default=0.02, help="평가용으로 떼어둘 비율")
    p.add_argument("--max-samples", type=int, default=None, help="(테스트용) 사용할 최대 샘플 수")
    p.add_argument("--num-proc", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    # 1) 모델 가중치/토크나이저 캐시 워밍 (safetensors + config + tokenizer 파일만)
    path = snapshot_download(args.model_id, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"])
    print(f"[model] {args.model_id} cached at {path}")

    tok = AutoTokenizer.from_pretrained(args.model_id)
    eos_id = tok.eos_token_id
    assert eos_id is not None, "토크나이저에 eos_token 이 없습니다."

    # 2) 데이터셋 로드
    ds = load_dataset(args.dataset, split="train")
    if args.max_samples:
        ds = ds.shuffle(seed=args.seed).select(range(min(args.max_samples, len(ds))))
    print(ds)

    def tokenize(example):
        prompt = format_prompt(example["instruction"], example.get("input", ""))
        # 프롬프트: add_special_tokens=True -> BOS 가 필요한 모델(Llama 등)이면 자동으로 붙음
        prompt_ids = tok(prompt, add_special_tokens=True)["input_ids"]
        # 응답: 특수 토큰 없이 토큰화한 뒤 EOS 를 직접 붙임 -> 생성 시 "언제 멈출지" 학습
        resp_ids = tok(example["output"], add_special_tokens=False)["input_ids"] + [eos_id]

        input_ids = (prompt_ids + resp_ids)[: args.max_len]
        labels = ([IGNORE_INDEX] * len(prompt_ids) + resp_ids)[: args.max_len]
        return {"input_ids": input_ids, "labels": labels, "length": len(input_ids)}

    ds = ds.map(tokenize, remove_columns=ds.column_names, num_proc=args.num_proc, desc="tokenizing")
    # 프롬프트가 너무 길어 응답이 전부 잘린 샘플은 학습 신호가 없으므로 제거
    ds = ds.filter(lambda x: any(l != IGNORE_INDEX for l in x["labels"]), num_proc=args.num_proc)

    split = ds.train_test_split(test_size=args.test_size, seed=args.seed)
    split.save_to_disk(args.out_dir)
    lengths = split["train"]["length"]
    print(f"[data] train={len(split['train']):,} test={len(split['test']):,} "
          f"avg_len={sum(lengths) / len(lengths):.0f} max_len={max(lengths)} -> {args.out_dir}")


if __name__ == "__main__":
    main()
