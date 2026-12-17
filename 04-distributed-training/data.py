"""
data.py - 토큰 바이너리(.bin) 파일을 읽어 학습 샘플을 만드는 Dataset

prepare_data.py 가 만든 train.bin / val.bin 은 GPT-2 토큰 ID 를 uint16 으로
"그냥 이어 붙인" 1차원 배열입니다 (nanoGPT 방식).
- 장점 1) np.memmap 으로 열기 때문에 RAM 에 전체를 올리지 않고 필요한 부분만 읽음
- 장점 2) 공유 스토리지(EFS)에 한 번만 만들어 두면 여러 GPU 프로세스(8개)가 동시에 읽어도 됨
- 장점 3) 토크나이저/datasets 라이브러리 없이 순수 numpy + torch 로 로딩 가능

같은 Dataset 을 native PyTorch 학습(train_native.py)과
HuggingFace Trainer 학습(train_hf.py) 양쪽에서 재사용합니다.
"""

import numpy as np
import torch
from torch.utils.data import Dataset


class TokenBinDataset(Dataset):
    """
    연속된 토큰 배열을 seq_len 길이의 겹치지 않는 블록으로 잘라 반환합니다.

    인덱스 i 의 샘플 = data[i*seq_len : i*seq_len + seq_len + 1]
      (다음 토큰 예측을 위해 1개를 더 읽음)

    Args:
        path:     .bin 파일 경로 (uint16 토큰 배열)
        seq_len:  한 샘플의 토큰 길이 (GPT-2 기본 1024)
        hf_format:
            False -> (x, y) 튜플 반환. y 는 x 를 한 칸 민 정답 (native 학습 루프용)
            True  -> {"input_ids": x, "labels": x} dict 반환.
                     HF 모델은 내부에서 labels 를 한 칸 shift 하므로 같은 텐서를 넣음
    """

    def __init__(self, path: str, seq_len: int, hf_format: bool = False):
        # mode="r": 읽기 전용 memmap. DataLoader worker 프로세스로 fork 되어도 안전.
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.seq_len = seq_len
        self.hf_format = hf_format
        # 마지막 토큰은 정답(y)용으로 1개가 더 필요하므로 -1
        self.num_samples = (len(self.data) - 1) // seq_len
        if self.num_samples <= 0:
            raise ValueError(f"{path} 의 토큰 수({len(self.data)})가 seq_len({seq_len})보다 작습니다.")

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        start = idx * self.seq_len
        # uint16 -> int64 : nn.Embedding / cross_entropy 는 int64(long) 인덱스를 요구
        chunk = torch.from_numpy(self.data[start : start + self.seq_len + 1].astype(np.int64))
        if self.hf_format:
            # HF CausalLM: labels 를 그대로 넣으면 모델 내부에서 shift 해서 loss 계산
            ids = chunk[:-1]
            return {"input_ids": ids, "labels": ids.clone()}
        # native: 입력 x 와 "한 칸 민" 정답 y 를 직접 만들어 줌
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
