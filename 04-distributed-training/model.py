"""
model.py - 순수 PyTorch 로 작성한 GPT-2 스타일 Decoder-only Transformer

native 학습(train_native.py)에서 사용합니다. HuggingFace 의 모델 클래스를 쓰지 않고
nn.Module 만으로 구현해서 "프레임워크 없이 분산 학습이 어떻게 동작하는지"를 보여줍니다.

크기는 MODEL_PRESETS 로 GPT-2 small(124M) ~ xl(1.56B) 중 선택합니다. 워크샵 기본값은 large(774M).
HF 버전(train_hf.py)의 GPT2LMHeadModel 과 크기를 맞춰 두었기 때문에
두 방식의 처리량(tokens/sec)과 loss 를 직접 비교해 볼 수 있습니다.

구조:
    tokens -> [token embedding + position embedding]
           -> Block x n_layer  ( LayerNorm -> Causal Self-Attention -> residual
                                 LayerNorm -> MLP(GELU)              -> residual )
           -> LayerNorm -> lm_head(= token embedding 과 가중치 공유) -> logits
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint


# GPT-2 공식 크기 프리셋: (n_layer, n_head, n_embd) -> 파라미터 수(weight tying 기준)
MODEL_PRESETS = {
    "small": (12, 12, 768),    # 124M
    "medium": (24, 16, 1024),  # 350M
    "large": (36, 20, 1280),   # 774M   <- 워크샵 기본값
    "xl": (48, 25, 1600),      # 1.56B
}

# GPU 별 bf16 dense Tensor Core 이론 성능 (sparsity 제외) - MFU 계산용
GPU_PEAK_BF16_FLOPS = {
    "L40S": 362e12,
    "L4": 121e12,
    "A10G": 70e12,
    "A100": 312e12,
    "H100": 989e12,
    "H200": 989e12,
}


def gpu_peak_flops(device_name: str) -> float:
    """torch.cuda.get_device_name() 문자열로 이론 성능을 찾음 (모르면 nan -> MFU 표시 안 함)."""
    # 긴 이름부터 비교: "L40S" 가 "L4" 보다 먼저 매칭되도록
    for key in sorted(GPU_PEAK_BF16_FLOPS, key=len, reverse=True):
        if key in device_name:
            return GPU_PEAK_BF16_FLOPS[key]
    return float("nan")


@dataclass
class GPTConfig:
    # GPT-2 vocab(50257)을 64의 배수인 50304로 올림 -> GPU 행렬곱 효율이 좋아짐 (nanoGPT 트릭)
    vocab_size: int = 50304
    block_size: int = 1024  # 최대 시퀀스 길이 (position embedding 크기)
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    dropout: float = 0.0  # 사전학습에서는 보통 0
    # True 면 블록마다 activation checkpointing: 중간 activation 을 저장하지 않고 backward 때 재계산
    #   -> 메모리 대폭 절약(배치 키우기 가능), 연산량 약 +30%
    activation_checkpointing: bool = False


class CausalSelfAttention(nn.Module):
    """멀티헤드 causal self-attention. PyTorch SDPA(Flash/Memory-efficient attention) 사용."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd 는 n_head 로 나누어 떨어져야 합니다"
        self.n_head = cfg.n_head
        self.n_embd = cfg.n_embd
        self.dropout = cfg.dropout
        # Q, K, V 를 한 번의 행렬곱으로 계산 (출력 차원 3 * n_embd)
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        # 헤드들을 합친 뒤의 출력 projection
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        # GPT-2 논문: residual 로 들어가는 projection 은 레이어 수에 따라 초기값을 작게
        self.proj.RESIDUAL_SCALE_INIT = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape  # batch, sequence length, embedding dim
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # (B, T, C) -> (B, n_head, T, head_dim)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)
        # is_causal=True: 미래 토큰을 보지 못하도록 하삼각 마스크 자동 적용
        # GPU 에서는 FlashAttention 커널이 자동 선택됨 (L40S / L4 = Ada 아키텍처 지원)
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        # (B, n_head, T, head_dim) -> (B, T, C)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class MLP(nn.Module):
    """Position-wise Feed Forward: C -> 4C -> GELU -> C"""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)
        self.proj.RESIDUAL_SCALE_INIT = True
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x), approximate="tanh")))


class Block(nn.Module):
    """Transformer 블록 1개 (Pre-LayerNorm 구조).

    FSDP 에서는 이 Block 단위로 fully_shard() 를 적용합니다.
    -> 각 Block 의 forward 직전에 파라미터를 all-gather 하고, 끝나면 다시 해제하여
       GPU 메모리에 "전체 모델"이 아닌 "현재 계산 중인 블록"만 올라가게 됩니다.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))  # residual connection 1
        x = x + self.mlp(self.ln2(x))  # residual connection 2
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # token embedding
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # (학습되는) position embedding
        self.drop = nn.Dropout(cfg.dropout)
        # nn.ModuleList 로 두어야 FSDP 에서 self.blocks 를 순회하며 블록별로 감쌀 수 있음
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        # Weight tying: 입력 임베딩과 출력 projection 이 같은 가중치를 공유 (파라미터 ~38M 절약)
        # 두 모듈 모두 root 모듈에 있으므로 FSDP root 단위에서 함께 샤딩되어 문제 없음
        self.lm_head.weight = self.wte.weight

        self.apply(self._init_weights)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if getattr(module, "RESIDUAL_SCALE_INIT", False):
                # 블록마다 residual 이 2번 더해지므로 sqrt(2 * n_layer) 로 나눔
                std *= (2 * self.cfg.n_layer) ** -0.5
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        # weight tying 때문에 parameters() 는 공유 텐서를 1번만 셉니다
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """
        Args:
            idx:     (B, T) 입력 토큰 ID
            targets: (B, T) 정답 토큰 ID (idx 를 한 칸 민 것). None 이면 loss 를 계산하지 않음
        Returns:
            (logits, loss)
        """
        B, T = idx.shape
        assert T <= self.cfg.block_size, f"시퀀스 길이 {T} > block_size {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            if self.cfg.activation_checkpointing and self.training:
                # use_reentrant=False: 권장 구현 (DDP/FSDP2 와 호환, 입력이 grad 를 요구하지 않아도 동작)
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            # loss 는 수치 안정성을 위해 fp32 로 계산
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


def estimate_flops_per_token(cfg: GPTConfig, n_params: int) -> float:
    """학습(forward+backward) 시 토큰 1개당 FLOPs 근사치 (PaLM 논문 부록 B).

    6N (dense 행렬곱) + 12 * L * H * Q * T (attention) 로 계산하며,
    MFU(Model FLOPs Utilization) 출력에 사용합니다.
    """
    L, H, Q, T = cfg.n_layer, cfg.n_head, cfg.n_embd // cfg.n_head, cfg.block_size
    return 6 * n_params + 12 * L * H * Q * T


if __name__ == "__main__":
    # 간단 확인: python model.py
    m = GPT(GPTConfig())
    print(f"params: {m.num_params() / 1e6:.1f}M")
    x = torch.randint(0, 50257, (2, 64))
    _, loss = m(x, x)
    print("loss (랜덤 초기화, 약 ln(50304)=10.8 근처여야 정상):", loss.item())
    _ = math  # (lint 용)
