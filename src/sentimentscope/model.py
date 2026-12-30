"""A transformer encoder classifier written from scratch in PyTorch."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from sentimentscope.data import PAD_ID


@dataclass
class ModelConfig:
    vocab_size: int = 30522
    num_classes: int = 2
    d_embed: int = 128
    num_layers: int = 4
    num_heads: int = 4
    dropout: float = 0.1
    max_length: int = 128
    # The two switches studied in the ablation.
    causal: bool = False  # True: a token only attends to earlier tokens, as in GPT
    mask_padding: bool = True  # False: padding is attended to and averaged like real text


class MultiHeadAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.num_heads = config.num_heads
        self.query_key_value = nn.Linear(config.d_embed, 3 * config.d_embed)
        self.output = nn.Linear(config.d_embed, config.d_embed)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, allowed):
        """`allowed` is True where a token (row) may attend to another token (column)."""
        batch, length, d_embed = x.shape
        qkv = self.query_key_value(x).view(batch, length, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)  # each (batch, heads, length, head_size)

        scores = q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1])
        weights = scores.masked_fill(~allowed, float("-inf")).softmax(dim=-1)
        attended = self.dropout(weights) @ v

        attended = attended.transpose(1, 2).reshape(batch, length, d_embed)
        return self.dropout(self.output(attended))


class Block(nn.Module):
    """Pre-norm transformer block: attention, then a feed-forward network."""

    def __init__(self, config):
        super().__init__()
        self.attention_norm = nn.LayerNorm(config.d_embed)
        self.attention = MultiHeadAttention(config)
        self.feed_forward = nn.Sequential(
            nn.LayerNorm(config.d_embed),
            nn.Linear(config.d_embed, 4 * config.d_embed),
            nn.GELU(),
            nn.Linear(4 * config.d_embed, config.d_embed),
            nn.Dropout(config.dropout),
        )

    def forward(self, x, allowed):
        x = x + self.attention(self.attention_norm(x), allowed)
        return x + self.feed_forward(x)


class SentimentTransformer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_embed)
        self.position_embedding = nn.Embedding(config.max_length, config.d_embed)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.num_layers)])
        self.norm = nn.LayerNorm(config.d_embed)
        self.classifier = nn.Linear(config.d_embed, config.num_classes)

    def forward(self, ids):
        """Map token ids (batch, length) to logits (batch, num_classes)."""
        length = ids.shape[1]
        real = ids != PAD_ID if self.config.mask_padding else torch.ones_like(ids, dtype=torch.bool)
        allowed = real[:, None, None, :]  # broadcasts over heads and query positions
        if self.config.causal:
            allowed = allowed & torch.ones(
                length, length, dtype=torch.bool, device=ids.device
            ).tril()

        x = self.token_embedding(ids) + self.position_embedding.weight[:length]
        for block in self.blocks:
            x = block(x, allowed)
        x = self.norm(x)

        # Average over real tokens only.
        weights = real.unsqueeze(-1).to(x.dtype)
        return self.classifier((x * weights).sum(dim=1) / weights.sum(dim=1))
