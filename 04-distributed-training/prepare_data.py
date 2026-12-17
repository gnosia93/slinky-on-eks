"""
prepare_data.py - WikiText-103 을 GPT-2 토크나이저로 토큰화하여 train.bin / val.bin 생성

왜 학습 전에 미리 토큰화하나?
  - 여러 GPU 프로세스(8개)가 각자 데이터셋을 다운로드/토큰화하면 시간 낭비 + HF Hub rate limit 위험
  - 공유 스토리지(/shared, EFS)에 한 번만 만들어 두고 모든 노드가 같은 파일을 읽음
  - 학습 job 에서는 HF_HUB_OFFLINE=1 로 네트워크 접근 없이 실행 가능

출력 (기본 /shared/data/wikitext103/):
  train.bin  : uint16 토큰 배열 (약 1.2억 토큰, ~240MB)
  val.bin    : uint16 토큰 배열
  meta.json  : vocab 크기 등 메타 정보

실행: sbatch prepare_data.sbatch   (또는 로그인 노드에서 python prepare_data.py)
"""

import argparse
import itertools
import json
import os

import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="/shared/data/wikitext103")
    p.add_argument("--dataset", default="Salesforce/wikitext")
    p.add_argument("--subset", default="wikitext-103-raw-v1")
    p.add_argument("--tokenizer", default="openai-community/gpt2")
    p.add_argument("--num-proc", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    p.add_argument("--max-samples", type=int, default=None, help="(테스트용) split 당 사용할 최대 행 수")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    # 문서를 통째로 토큰화하므로 "1024 토큰 초과" 경고를 끄기 위해 최대 길이를 크게 설정
    tok.model_max_length = int(1e12)
    eos = tok.eos_token_id  # GPT-2: <|endoftext|> = 50256

    # HF Hub 에서 다운로드 (HF_HOME 캐시에 저장됨)
    ds = load_dataset(args.dataset, args.subset)
    print(ds)

    def tokenize(batch):
        # wikitext 는 "한 줄 = 한 행" 구조. 빈 줄은 앞에서 filter 로 제거
        ids = tok(batch["text"], add_special_tokens=False)["input_ids"]
        return {"ids": ids, "len": [len(x) for x in ids]}

    for split, fname in [("train", "train.bin"), ("validation", "val.bin")]:
        d = ds[split]
        if args.max_samples:
            d = d.select(range(min(args.max_samples, len(d))))
        d = d.filter(lambda x: len(x["text"].strip()) > 0, num_proc=args.num_proc)
        d = d.map(tokenize, batched=True, remove_columns=d.column_names, num_proc=args.num_proc,
                  desc=f"tokenizing {split}")

        # 각 행 뒤에 eos 를 1개씩 붙이므로 총 길이 = sum(len) + 행 수
        total = int(np.sum(d["len"], dtype=np.int64)) + len(d)
        path = os.path.join(args.out_dir, fname)
        # GPT-2 vocab(50257) < 65536 이므로 uint16 으로 충분 (int64 대비 1/4 용량)
        arr = np.memmap(path, dtype=np.uint16, mode="w+", shape=(total,))
        idx = 0
        for batch in d.iter(batch_size=10_000):
            flat = np.fromiter(
                itertools.chain.from_iterable(ids + [eos] for ids in batch["ids"]),
                dtype=np.uint16,
            )
            arr[idx : idx + len(flat)] = flat
            idx += len(flat)
        arr.flush()
        assert idx == total
        print(f"[{split}] {len(d):,} rows -> {total:,} tokens -> {path}")

    meta = {
        "tokenizer": args.tokenizer,
        "vocab_size": len(tok),
        # native GPT 는 64 배수로 패딩한 vocab 을 사용 (행렬곱 효율)
        "vocab_size_padded": ((len(tok) + 63) // 64) * 64,
        "eos_token_id": eos,
        "dtype": "uint16",
    }
    json.dump(meta, open(os.path.join(args.out_dir, "meta.json"), "w"), indent=2)
    print("meta:", meta)


if __name__ == "__main__":
    main()
