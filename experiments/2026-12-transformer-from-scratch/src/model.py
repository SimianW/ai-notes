import math

import torch
from torch import nn


def scaled_dot_product_attention(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    causal: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Self-attention: Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    Args:
        Q, K, V: tensors of shape (..., T, d_k). Row i is token i.
        causal: if True, query i may only attend to keys j <= i.

    Returns:
        (output, weights) with shapes (..., T, d_k) and (..., T, T).
        Each row of ``weights`` sums to 1.
    """

    d_k = Q.shape[-1]
    n = Q.shape[-2]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)  # (batch, heads, t, t)

    if (causal):
        mask = torch.ones(n, n, dtype=torch.bool, device=scores.device)
        mask = torch.triu(mask, diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))

    weights = torch.softmax(scores, dim=-1)

    return weights @ V, weights


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with learned projections W_q, W_k, W_v, W_o."""

    def __init__(self, d_model: int, num_heads: int, causal: bool = True):
        super().__init__()

        assert d_model % num_heads == 0

        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.causal = causal

        self.inner_dim = self.num_heads * self.d_head

        self.W_q = nn.Linear(d_model, self.inner_dim)
        self.W_k = nn.Linear(d_model, self.inner_dim)
        self.W_v = nn.Linear(d_model, self.inner_dim)
        self.W_o = nn.Linear(self.inner_dim, d_model)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, d_model) -> (out (B, T, d_model), weights (B, num_heads, T, T))."""

        x_q = self.W_q(x)
        x_k = self.W_k(x)
        x_v = self.W_v(x)

        x_q = x_q.view(x_q.shape[0], x_q.shape[1], self.num_heads, self.d_head).transpose(1, 2)
        x_k = x_k.view(x_k.shape[0], x_k.shape[1], self.num_heads, self.d_head).transpose(1, 2)
        x_v = x_v.view(x_v.shape[0], x_v.shape[1], self.num_heads, self.d_head).transpose(1, 2)

        out, weights = scaled_dot_product_attention(x_q, x_k, x_v, causal=self.causal)

        out = out.transpose(1, 2).reshape(out.shape[0], out.shape[2], self.inner_dim)

        out = self.W_o(out)

        return out, weights


def sinusoidal_positional_encoding(max_len: int, d_model: int) -> torch.Tensor:
    """Ch. 20 sinusoidal PE: shape (max_len, d_model)."""
    pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


class TransformerBlock(nn.Module):
    """Ch. 21 decoder block: causal MHA + Add & Norm, then FFN + Add & Norm."""

    def __init__(
        self, d_model: int, num_heads: int, d_ff: int, dropout: float = 0.1
    ):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, causal=True)
        self.ln1 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """x: (B, T, d_model) -> (out (B, T, d_model), attn_weights (B, H, T, T))."""

        attn_out, weights = self.attn(x)

        x = self.ln1(x + self.drop(attn_out))

        x = self.ln2(x + self.drop(self.ffn(x)))

        return x, weights


class TinyDecoderLM(nn.Module):
    """Minimal GPT-style decoder-only Transformer (Ch. 21)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        d_ff: int = 256,
        max_len: int = 64,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_idx)
        self.register_buffer("pe", sinusoidal_positional_encoding(max_len, d_model))
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight  # weight tying

    def forward(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """idx: (B, T) token IDs -> (logits (B, T, vocab_size), last_weights (B, H, T, T))."""
        _, T = idx.shape
        idx = self.drop(self.embed(idx) + self.pe[:T])

        for block in self.blocks:
            idx, last_weights = block(idx)

        return self.lm_head(idx), last_weights
