"""
Lightweight post-encoder debias modules (evaluation copy).
Identical to the training-side version.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelDebias(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.bias


class GatedChannelDebias(nn.Module):
    def __init__(self, dim: int, hidden_dim: int = 256):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, dim), nn.Sigmoid(),
        )
        self.correction = nn.Sequential(
            nn.Linear(dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, dim),
        )
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.gate(x) * self.correction(x)


class CrossAttentionDebias(nn.Module):
    def __init__(self, dim: int, n_anchors: int = 8, n_heads: int = 4):
        super().__init__()
        self.anchors = nn.Parameter(torch.randn(n_anchors, dim) * 0.02)
        self.cross_attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.scale = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        anchors = self.anchors.unsqueeze(0).expand(x.shape[0], -1, -1)
        correction, _ = self.cross_attn(x, anchors, anchors)
        out = x + self.scale.tanh() * correction
        if squeeze:
            out = out.squeeze(0)
        return out


DEBIAS_REGISTRY = {
    "channel": ChannelDebias,
    "gated": GatedChannelDebias,
    "crossattn": CrossAttentionDebias,
}


def build_debias_module(name: str, dim: int, **kwargs) -> nn.Module:
    if name not in DEBIAS_REGISTRY:
        raise ValueError(f"Unknown debias module: {name}. Choose from {list(DEBIAS_REGISTRY.keys())}")
    return DEBIAS_REGISTRY[name](dim, **kwargs)
