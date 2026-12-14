"""
TransformerScorerWithRegistersAdaptive: Per-Token-Per-Register Mixed Lambda

This module implements a TransformerScorer with learnable register tokens
and per-token-per-register adaptive lambda for fine-grained gating control.

Key design:
1. Learnable register tokens as global anchors
2. MLP predicts M lambda values per image token (one per register)
3. Softmax-normalized register attention prevents unbounded score amplification
4. score[i] = Mean(I)[i] * (1 + Σ_m λ[i,m] · softmax(attn_to_reg[i,:])[m])

Author: ACM MM 2026 Submission
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AdaptiveLambdaPredictor(nn.Module):
    """
    Lightweight MLP to predict per-token-per-register lambda values.

    Args:
        in_features: Input feature dimension
        num_registers: Number of register tokens (output dimension)
        hidden_dim: Hidden dimension of the MLP
        init_scale: Initialization scale for weights
    """

    def __init__(
        self,
        in_features: int,
        num_registers: int = 4,
        hidden_dim: int = 256,
        init_scale: float = 0.01
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_registers)
        )
        self._init_weights(init_scale)

    def _init_weights(self, scale: float):
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=scale)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Visual tokens [B, N, D]
        Returns:
            Lambda values [B, N, M], bounded in (-1, 1) by tanh
        """
        return torch.tanh(self.mlp(x))  # [B, N, M]


class TransformerScorerWithRegistersAdaptive(nn.Module):
    """
    Lightweight Transformer Scorer with Register Tokens and Per-Token-Per-Register Lambda.

    Each image token gets M lambda values (one per register) predicted by an MLP,
    enabling per-token gating of each individual register's contribution.

    Score formula: score[i] = Mean(I)[i] * (1 + Σ_m λ[i,m] · softmax(attn_to_reg[i,:])[m])

    Args:
        in_features: Input feature dimension (3584 for 7B, 2048 for 3B)
        hidden_dim: Hidden dimension for K/Q projections
        num_registers: Number of learnable register tokens (default: 4)
        lambda_hidden_dim: Hidden dimension for lambda predictor MLP (default: 256)
        init_scale: Scale for K/Q weight initialization (default: 0.0001)
        register_init_scale: Scale for register initialization (default: 0.5)
        lambda_init_scale: Scale for lambda predictor initialization (default: 0.01)
        softmax_temperature: Temperature for softmax weighting (default: 1.0)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 1792,
        num_registers: int = 4,
        lambda_hidden_dim: int = 256,
        init_scale: float = 0.0001,
        register_init_scale: float = 0.5,
        lambda_init_scale: float = 0.01,
        softmax_temperature: float = 1.0,
        score_aware_modulation: bool = False,
        margin_gating: bool = False,
        margin_sigma: float = 2.0,
        modulation_scale: float = 1.0,
        mask_register: int = -1,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.lambda_hidden_dim = lambda_hidden_dim
        self.softmax_temperature = softmax_temperature
        self.score_aware_modulation = score_aware_modulation
        self.margin_gating = margin_gating
        self.margin_sigma = margin_sigma
        self.modulation_scale = modulation_scale
        self.mask_register = mask_register

        self.registers = nn.Parameter(
            torch.randn(num_registers, in_features) * register_init_scale
        )

        self.lambda_predictor = AdaptiveLambdaPredictor(
            in_features=in_features,
            num_registers=num_registers,
            hidden_dim=lambda_hidden_dim,
            init_scale=lambda_init_scale
        )

        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Visual tokens [B, N, D]
        Returns:
            Importance scores [B, N]
        """
        B, N, D = x.shape
        M = self.num_registers

        regs = self.registers.unsqueeze(0).expand(B, -1, -1)  # [B, M, D]
        combined = torch.cat([regs, x], dim=1)                # [B, M+N, D]

        k = self.k_proj(combined)  # [B, M+N, hidden_dim]
        q = self.q_proj(combined)  # [B, M+N, hidden_dim]

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)

        attn_from_images = attn_weights[:, M:, :]   # [B, N, M+N]
        attn_to_regs = attn_from_images[:, :, :M]   # [B, N, M]
        attn_to_images = attn_from_images[:, :, M:]  # [B, N, N]

        mean_I = attn_to_images.mean(dim=-1)  # [B, N]

        reg_attn_norm = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)  # [B, N, M]
        lambda_vals = self.lambda_predictor(x)  # [B, N, M]
        if 0 <= self.mask_register < M:
            lambda_vals = lambda_vals.clone()
            lambda_vals[:, :, self.mask_register] = 0.0

        modulation = (reg_attn_norm * lambda_vals).sum(dim=-1)  # [B, N], bounded ~(-1, 1)
        if self.score_aware_modulation:
            with torch.no_grad():
                min_mean = mean_I.min(dim=-1, keepdim=True).values
                max_mean = mean_I.max(dim=-1, keepdim=True).values
                importance = (mean_I - min_mean) / (max_mean - min_mean + 1e-8)
            scores = mean_I * (1 + importance * modulation)
        elif self.margin_gating:
            with torch.no_grad():
                mu = mean_I.mean(dim=-1, keepdim=True)
                sigma = mean_I.std(dim=-1, keepdim=True)
                margin = (mean_I - mu).abs() / (sigma + 1e-8)
                margin_gate = torch.clamp(margin / self.margin_sigma, 0.0, 1.0)
            scores = mean_I * (1 + margin_gate * modulation)
        else:
            scores = mean_I * (1 + self.modulation_scale * modulation)

        return scores

    def forward_with_intermediates(self, x: torch.Tensor) -> dict:
        """Return all intermediate variables for visualization."""
        B, N, D = x.shape
        M = self.num_registers

        regs = self.registers.unsqueeze(0).expand(B, -1, -1)
        combined = torch.cat([regs, x], dim=1)
        k = self.k_proj(combined)
        q = self.q_proj(combined)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)

        attn_from_images = attn_weights[:, M:, :]
        attn_to_regs = attn_from_images[:, :, :M]
        attn_to_images = attn_from_images[:, :, M:]
        mean_I = attn_to_images.mean(dim=-1)

        reg_attn_norm = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)
        lambda_vals = self.lambda_predictor(x)  # [B, N, M]
        if 0 <= self.mask_register < M:
            lambda_vals = lambda_vals.clone()
            lambda_vals[:, :, self.mask_register] = 0.0
        modulation = (reg_attn_norm * lambda_vals).sum(dim=-1)  # [B, N]
        if self.score_aware_modulation:
            with torch.no_grad():
                min_mean = mean_I.min(dim=-1, keepdim=True).values
                max_mean = mean_I.max(dim=-1, keepdim=True).values
                importance = (mean_I - min_mean) / (max_mean - min_mean + 1e-8)
                margin_gate = torch.ones_like(mean_I)
            scores = mean_I * (1 + importance * modulation)
        elif self.margin_gating:
            with torch.no_grad():
                mu = mean_I.mean(dim=-1, keepdim=True)
                sigma = mean_I.std(dim=-1, keepdim=True)
                margin = (mean_I - mu).abs() / (sigma + 1e-8)
                margin_gate = torch.clamp(margin / self.margin_sigma, 0.0, 1.0)
                importance = torch.ones_like(mean_I)
            scores = mean_I * (1 + margin_gate * modulation)
        else:
            importance = torch.ones_like(mean_I)
            margin_gate = torch.ones_like(mean_I)
            scores = mean_I * (1 + self.modulation_scale * modulation)

        return {
            'scores': scores,
            'mean_I': mean_I,
            'lambda_vals': lambda_vals,
            'modulation': modulation,
            'modulation_scale': self.modulation_scale,
            'importance': importance,
            'margin_gate': margin_gate,
            'attn_to_regs': attn_to_regs,
            'reg_weights': reg_attn_norm,
        }

    def get_lambda_stats(self, x: torch.Tensor) -> dict:
        """Get lambda statistics for logging/debugging."""
        with torch.no_grad():
            lambda_vals = self.lambda_predictor(x)  # [B, N, M]
            stats = {}
            for m in range(self.num_registers):
                vals = lambda_vals[:, :, m]
                stats[f'lambda_reg{m}_mean'] = vals.mean().item()
                stats[f'lambda_reg{m}_std'] = vals.std().item()
            return stats

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, '
            f'hidden_dim={self.hidden_dim}, '
            f'num_registers={self.num_registers}, '
            f'lambda_hidden_dim={self.lambda_hidden_dim}, '
            f'softmax_temperature={self.softmax_temperature}, '
            f'score_aware_modulation={self.score_aware_modulation}, '
            f'margin_gating={self.margin_gating}, '
            f'margin_sigma={self.margin_sigma}, '
            f'modulation_scale={self.modulation_scale}, '
            f'mask_register={self.mask_register}'
        )


if __name__ == '__main__':
    print("Testing TransformerScorerWithRegistersAdaptive (Per-Token-Per-Register Lambda)...")

    scorer_7b = TransformerScorerWithRegistersAdaptive(
        in_features=3584,
        hidden_dim=1792,
        num_registers=4,
        lambda_hidden_dim=256
    )
    x_7b = torch.randn(2, 220, 3584)
    scores_7b = scorer_7b(x_7b)
    print(f"7B Model - Input: {x_7b.shape}, Output: {scores_7b.shape}")

    lambda_stats = scorer_7b.get_lambda_stats(x_7b)
    print(f"7B Model - λ stats: {lambda_stats}")

    scorer_3b = TransformerScorerWithRegistersAdaptive(
        in_features=2048,
        hidden_dim=1024,
        num_registers=4,
        lambda_hidden_dim=128
    )
    x_3b = torch.randn(1, 100, 2048)
    scores_3b = scorer_3b(x_3b)
    print(f"3B Model - Input: {x_3b.shape}, Output: {scores_3b.shape}")

    loss = scores_7b.sum()
    loss.backward()
    print(f"Registers gradient exists: {scorer_7b.registers.grad is not None}")
    print(f"Lambda predictor gradient exists: {scorer_7b.lambda_predictor.mlp[0].weight.grad is not None}")

    total_params = sum(p.numel() for p in scorer_7b.parameters())
    lambda_params = sum(p.numel() for p in scorer_7b.lambda_predictor.parameters())
    register_params = scorer_7b.registers.numel()
    print(f"\nParameter counts (7B model):")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Register parameters: {register_params:,}")
    print(f"  Lambda predictor parameters: {lambda_params:,}")

    print("\nAll tests passed!")
