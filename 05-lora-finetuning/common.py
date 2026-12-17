"""
common.py - LoRA 실습(native / HF) 에서 공통으로 쓰는 프롬프트 템플릿과 collator

SFT(Supervised Fine-Tuning) 데이터 형식
  input_ids = [프롬프트 토큰 ...] + [응답 토큰 ...] + [EOS]
  labels    = [-100 ...         ] + [응답 토큰 ...] + [EOS]
                 ^ 프롬프트 부분은 -100 으로 마스킹 -> loss 계산에서 제외
  => 모델은 "지시문을 보고 응답을 생성하는 법"만 학습하고, 지시문 자체를 외우지 않음
"""

import torch

# Alpaca 원본 프롬프트 템플릿 (Stanford Alpaca)
PROMPT_WITH_INPUT = (
    "Below is an instruction that describes a task, paired with an input that provides further context. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Input:\n{input}\n\n### Response:\n"
)
PROMPT_NO_INPUT = (
    "Below is an instruction that describes a task. "
    "Write a response that appropriately completes the request.\n\n"
    "### Instruction:\n{instruction}\n\n### Response:\n"
)

# LoRA 를 붙일 Linear 레이어 이름 (Llama / Qwen / Mistral 계열 공통 이름)
#   attention: q_proj, k_proj, v_proj, o_proj
#   MLP      : gate_proj, up_proj, down_proj
# 모든 Linear 에 붙이면 품질이 가장 좋고(QLoRA 논문), 파라미터 증가는 여전히 1% 미만
DEFAULT_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

IGNORE_INDEX = -100  # PyTorch cross_entropy 의 기본 ignore_index


def format_prompt(instruction: str, input_text: str = "") -> str:
    """instruction(+input) 을 Alpaca 프롬프트 문자열로 변환."""
    if input_text and input_text.strip():
        return PROMPT_WITH_INPUT.format(instruction=instruction, input=input_text)
    return PROMPT_NO_INPUT.format(instruction=instruction)


class SFTCollator:
    """가변 길이 샘플들을 배치로 묶는 collator (오른쪽 padding).

    - 배치 내 최대 길이에 맞춰 padding (dynamic padding) -> 고정 길이 padding 보다 계산량 절약
    - 길이를 8의 배수로 맞춤 -> Tensor Core 효율
    - padding 위치: input_ids=pad_id, attention_mask=0, labels=-100
    native 학습 루프와 HF Trainer(data_collator=) 양쪽에서 그대로 사용합니다.
    """

    def __init__(self, pad_token_id: int, pad_to_multiple_of: int = 8):
        self.pad_id = pad_token_id
        self.multiple = pad_to_multiple_of

    def __call__(self, features):
        max_len = max(len(f["input_ids"]) for f in features)
        if self.multiple:
            max_len = (max_len + self.multiple - 1) // self.multiple * self.multiple

        input_ids, labels, attn = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = max_len - n
            input_ids.append(list(f["input_ids"]) + [self.pad_id] * pad)
            labels.append(list(f["labels"]) + [IGNORE_INDEX] * pad)
            attn.append([1] * n + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attn, dtype=torch.long),
        }


def get_decoder_layers(model):
    """HF CausalLM 에서 Transformer decoder layer 목록(nn.ModuleList)을 찾아 반환.

    FSDP 에서 레이어 단위로 fully_shard 하기 위해 사용합니다.
    Llama/Qwen/Mistral: model.model.layers,  GPT-2: model.transformer.h
    """
    base = getattr(model, "model", None) or getattr(model, "transformer", None)
    for name in ("layers", "h"):
        if base is not None and hasattr(base, name):
            return getattr(base, name)
    raise ValueError("decoder layer 목록을 찾을 수 없습니다. get_decoder_layers() 를 모델에 맞게 수정하세요.")
