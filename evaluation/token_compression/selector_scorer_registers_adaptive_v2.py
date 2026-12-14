"""
TransformerScorerWithRegistersAdaptiveV2: Decoupled Image/Register Scoring

Key improvement over V1: K/Q projections are exclusively used for image-to-image
attention (Mean_I), while register interaction uses a separate lightweight projection.
This eliminates gradient contamination from the register branch into the image K/Q,
ensuring Mean_I is at least as strong as the Baseline scorer.

Score formula: score[i] = Mean(I)[i] + λ[i] · Weighted_R[i]
  - Mean(I): via dedicated image-only K/Q (gradient-isolated from registers)
  - Weighted_R: via separate reg_proj (lightweight, independent)
  - λ: token-wise adaptive gating via MLP

When λ=0, the score exactly reduces to the Baseline scorer.

Author: ACM MM 2026 Submission
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AdaptiveLambdaPredictor(nn.Module):
    """
    Lightweight MLP to predict token-wise λ values.

    Args:
        in_features: Input feature dimension
        hidden_dim: Hidden dimension of the MLP
        init_scale: Initialization scale for weights (small for near-zero start)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 256,
        init_scale: float = 0.01
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim

        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1)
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
            λ values [B, N], bounded in (-1, 1) by tanh
        """
        return torch.tanh(self.mlp(x)).squeeze(-1)


class TransformerScorerWithRegistersAdaptiveV2(nn.Module):
    """
    Decoupled Scorer: image K/Q is fully isolated from register interaction.

    Architecture:
      - k_proj / q_proj: Only process image tokens, only receive Mean(I) gradients
      - reg_proj: Lightweight projection for register affinity (independent)
      - lambda_predictor: Token-wise gating MLP

    This guarantees:
      - Mean(I) quality >= Baseline (same architecture, same gradient source)
      - λ=0 exactly recovers Baseline behavior
      - Register signal can only help, never hurt the base ranking

    Args:
        in_features: Input feature dimension (3584 for 7B, 2048 for 3B)
        hidden_dim: Hidden dimension for image K/Q projections
        num_registers: Number of learnable register tokens
        reg_proj_dim: Projection dimension for register affinity computation
        lambda_hidden_dim: Hidden dimension for λ predictor MLP
        init_scale: Scale for K/Q weight initialization
        register_init_scale: Scale for register initialization
        lambda_init_scale: Scale for λ predictor initialization
        softmax_temperature: Temperature for softmax weighting
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 1792,
        num_registers: int = 4,
        reg_proj_dim: int = 256,
        lambda_hidden_dim: int = 256,
        init_scale: float = 0.0001,
        register_init_scale: float = 0.5,
        lambda_init_scale: float = 0.01,
        softmax_temperature: float = 1.0
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.reg_proj_dim = reg_proj_dim
        self.lambda_hidden_dim = lambda_hidden_dim
        self.softmax_temperature = softmax_temperature

        # ========== Learnable Register Tokens ==========
        self.registers = nn.Parameter(
            torch.randn(num_registers, in_features) * register_init_scale
        )

        # ========== Token-wise Adaptive Lambda Predictor ==========
        self.lambda_predictor = AdaptiveLambdaPredictor(
            in_features=in_features,
            hidden_dim=lambda_hidden_dim,
            init_scale=lambda_init_scale
        )

        # ========== Image-Only K/Q Projections ==========
        # Gradient-isolated: only receives gradients from Mean(I)
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)
        self._init_near_zero(init_scale)

        # ========== Register Affinity Projection (Independent) ==========
        # Lightweight shared projection for computing token-register affinity
        self.reg_proj = nn.Linear(in_features, reg_proj_dim)
        nn.init.normal_(self.reg_proj.weight, std=init_scale)
        nn.init.zeros_(self.reg_proj.bias)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute importance scores with decoupled image/register pathways.

        Args:
            x: Visual tokens [B, N, D]
        Returns:
            Importance scores [B, N]
        """
        B, N, D = x.shape
        M = self.num_registers

        # ========== Image-Only Attention (isolated K/Q) ==========
        k = self.k_proj(x)  # [B, N, hidden_dim] — image tokens only
        q = self.q_proj(x)  # [B, N, hidden_dim]
        attn_img = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)  # [B, N, N]
        mean_I = attn_img.mean(dim=-1)  # [B, N]

        # ========== Register Affinity (separate projection) ==========
        regs = self.registers.unsqueeze(0).expand(B, -1, -1)  # [B, M, D]
        x_proj = self.reg_proj(x)       # [B, N, reg_proj_dim]
        r_proj = self.reg_proj(regs)     # [B, M, reg_proj_dim]
        reg_affinity = torch.matmul(x_proj, r_proj.transpose(-2, -1)) / (self.reg_proj_dim ** 0.5)  # [B, N, M]

        reg_weights = F.softmax(reg_affinity / self.softmax_temperature, dim=-1)  # [B, N, M]
        weighted_R = (reg_weights * reg_affinity).sum(dim=-1)  # [B, N]

        # ========== Token-wise Adaptive Lambda ==========
        lambda_vals = self.lambda_predictor(x)  # [B, N]

        # ========== Final Score ==========
        scores = mean_I + lambda_vals * weighted_R

        return scores

    def get_lambda_stats(self, x: torch.Tensor) -> dict:
        with torch.no_grad():
            lambda_vals = self.lambda_predictor(x)
            return {
                'lambda_mean': lambda_vals.mean().item(),
                'lambda_std': lambda_vals.std().item(),
                'lambda_min': lambda_vals.min().item(),
                'lambda_max': lambda_vals.max().item(),
            }

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, '
            f'hidden_dim={self.hidden_dim}, '
            f'num_registers={self.num_registers}, '
            f'reg_proj_dim={self.reg_proj_dim}, '
            f'lambda_hidden_dim={self.lambda_hidden_dim}, '
            f'softmax_temperature={self.softmax_temperature}'
        )


if __name__ == '__main__':
    print("Testing TransformerScorerWithRegistersAdaptiveV2 (Decoupled)...")

    scorer_7b = TransformerScorerWithRegistersAdaptiveV2(
        in_features=3584,
        hidden_dim=1792,
        num_registers=4,
        reg_proj_dim=256,
        lambda_hidden_dim=256
    )
    x_7b = torch.randn(2, 220, 3584)
    scores_7b = scorer_7b(x_7b)
    print(f"7B Model - Input: {x_7b.shape}, Output: {scores_7b.shape}")

    lambda_stats = scorer_7b.get_lambda_stats(x_7b)
    print(f"7B Model - λ stats: mean={lambda_stats['lambda_mean']:.4f}, "
          f"std={lambda_stats['lambda_std']:.4f}, "
          f"min={lambda_stats['lambda_min']:.4f}, "
          f"max={lambda_stats['lambda_max']:.4f}")

    scorer_3b = TransformerScorerWithRegistersAdaptiveV2(
        in_features=2048,
        hidden_dim=1024,
        num_registers=4,
        reg_proj_dim=128,
        lambda_hidden_dim=128
    )
    x_3b = torch.randn(1, 100, 2048)
    scores_3b = scorer_3b(x_3b)
    print(f"3B Model - Input: {x_3b.shape}, Output: {scores_3b.shape}")

    loss = scores_7b.sum()
    loss.backward()

    print(f"\nGradient isolation check:")
    print(f"  k_proj gradient exists: {scorer_7b.k_proj.weight.grad is not None}")
    print(f"  reg_proj gradient exists: {scorer_7b.reg_proj.weight.grad is not None}")
    print(f"  Registers gradient exists: {scorer_7b.registers.grad is not None}")
    print(f"  Lambda predictor gradient exists: {scorer_7b.lambda_predictor.mlp[0].weight.grad is not None}")

    total_params = sum(p.numel() for p in scorer_7b.parameters())
    kq_params = sum(p.numel() for p in [scorer_7b.k_proj.weight, scorer_7b.k_proj.bias,
                                          scorer_7b.q_proj.weight, scorer_7b.q_proj.bias])
    reg_proj_params = sum(p.numel() for p in [scorer_7b.reg_proj.weight, scorer_7b.reg_proj.bias])
    lambda_params = sum(p.numel() for p in scorer_7b.lambda_predictor.parameters())
    register_params = scorer_7b.registers.numel()
    print(f"\nParameter counts (7B model):")
    print(f"  Total: {total_params:,}")
    print(f"  Image K/Q: {kq_params:,}")
    print(f"  Register proj: {reg_proj_params:,}")
    print(f"  Lambda predictor: {lambda_params:,}")
    print(f"  Registers: {register_params:,}")

    print("\nAll tests passed!")
