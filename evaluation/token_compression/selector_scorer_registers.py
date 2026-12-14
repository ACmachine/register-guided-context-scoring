"""
TransformerScorerWithRegisters: VisionSelector + Registers Extension

This module implements a TransformerScorer with learnable register tokens
for improved visual token importance scoring through global context aggregation.

Key innovations:
1. Learnable register tokens as global anchors
2. Separated aggregation: Mean(I) + λ·Softmax_Weighted(R)
3. Learnable λ parameter for adaptive fusion

Author: ACM MM 2026 Submission
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class TransformerScorerWithRegisters(nn.Module):
    """
    Lightweight Transformer Scorer with Register Tokens for importance scoring.

    Register tokens provide global context to improve scoring consistency.
    Uses separated aggregation to avoid signal dilution:
        score = Mean(attn_to_images) + λ · Softmax_Weighted(attn_to_registers)

    Args:
        in_features: Input feature dimension (3584 for 7B, 2048 for 3B)
        hidden_dim: Hidden dimension for K/Q projections
        num_registers: Number of learnable register tokens (default: 4)
        init_scale: Scale for K/Q weight initialization (default: 0.0001)
        register_init_scale: Scale for register initialization (default: 0.5)
        lambda_init: Initial value for λ parameter before sigmoid (default: -2.2 for ~0.1)
        softmax_temperature: Temperature for softmax weighting (default: 1.0)

    Note:
        λ uses tanh activation to allow both positive and negative values.
        - λ > 0: Register attention increases importance (Registers = Global Anchors)
        - λ < 0: Register attention decreases importance (Registers = Attention Sinks)
        The network learns the correct sign during training.
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 1792,
        num_registers: int = 4,
        init_scale: float = 0.0001,
        register_init_scale: float = 0.5,
        lambda_init: float = 0.0,  # tanh(0) = 0, neutral start
        softmax_temperature: float = 1.0
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.softmax_temperature = softmax_temperature

        # ========== Learnable Register Tokens ==========
        # Initialized with larger scale (0.5) to ensure meaningful interaction
        self.registers = nn.Parameter(
            torch.randn(num_registers, in_features) * register_init_scale
        )

        # ========== Learnable λ for fusion control ==========
        # Uses tanh activation: λ = tanh(lambda_param) ∈ (-1, 1)
        # Allows network to learn whether registers represent:
        #   - Global anchors (λ > 0): high register attention = important
        #   - Attention sinks (λ < 0): high register attention = unimportant
        # Initial value 0.0 starts with Mean(I) only, letting network discover the sign
        self.lambda_param = nn.Parameter(torch.tensor(lambda_init))

        # ========== K/Q Projection Layers ==========
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        # Initialize K/Q with near-zero values (same as original)
        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        """Initialize K/Q parameters with small values to ensure near-zero output initially."""
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute importance scores for visual tokens using register-augmented attention.

        Args:
            x: Visual tokens of shape [B, N, D]
               (B: batch size, N: token count, D: embedding dim)

        Returns:
            torch.Tensor: Importance scores for image tokens only, shape [B, N]
        """
        B, N, D = x.shape
        M = self.num_registers

        # ========== Step 1: Expand registers to batch dimension ==========
        # registers: [M, D] -> [B, M, D]
        regs = self.registers.unsqueeze(0).expand(B, -1, -1)

        # ========== Step 2: Concatenate [registers, image_tokens] ==========
        # combined: [B, M+N, D]
        combined = torch.cat([regs, x], dim=1)

        # ========== Step 3: K/Q projection ==========
        k = self.k_proj(combined)  # [B, M+N, hidden_dim]
        q = self.q_proj(combined)  # [B, M+N, hidden_dim]

        # ========== Step 4: Compute attention weights ==========
        # attn_weights: [B, M+N, M+N]
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)

        # ========== Step 5: Separated Aggregation ==========
        # For image tokens (positions M to M+N):
        # - Mean(I): average attention to other image tokens
        # - Softmax_Weighted(R): weighted attention to registers

        # Extract attention from image tokens (query) to all keys
        # attn_from_images: [B, N, M+N]
        attn_from_images = attn_weights[:, M:, :]

        # Attention to registers: [B, N, M]
        attn_to_regs = attn_from_images[:, :, :M]

        # Attention to image tokens: [B, N, N]
        attn_to_images = attn_from_images[:, :, M:]

        # Mean(I): Mean attention to image tokens
        mean_I = attn_to_images.mean(dim=-1)  # [B, N]

        # Softmax_Weighted(R): Weighted sum of attention to registers
        # Using softmax to create competition among registers
        reg_weights = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)  # [B, N, M]
        weighted_R = (reg_weights * attn_to_regs).sum(dim=-1)  # [B, N]

        # ========== Step 6: Fuse with learnable λ ==========
        # λ = tanh(lambda_param) ∈ (-1, 1)
        # Allows both positive (global anchors) and negative (attention sinks) roles
        lambda_val = torch.tanh(self.lambda_param)

        # Final score: Mean(I) + λ · Softmax_Weighted(R)
        # If λ > 0: high register attention → higher score (keep token)
        # If λ < 0: high register attention → lower score (drop token)
        scores = mean_I + lambda_val * weighted_R

        return scores

    def get_lambda(self) -> float:
        """Get the current λ value (for logging/debugging)."""
        return torch.tanh(self.lambda_param).item()

    def extra_repr(self) -> str:
        return (
            f'in_features={self.in_features}, '
            f'hidden_dim={self.hidden_dim}, '
            f'num_registers={self.num_registers}, '
            f'softmax_temperature={self.softmax_temperature}'
        )


if __name__ == '__main__':
    # Test the module
    print("Testing TransformerScorerWithRegisters...")

    # Test for 7B model dimensions
    scorer_7b = TransformerScorerWithRegisters(
        in_features=3584,
        hidden_dim=1792,
        num_registers=4
    )
    x_7b = torch.randn(2, 220, 3584)  # batch=2, tokens=220
    scores_7b = scorer_7b(x_7b)
    print(f"7B Model - Input: {x_7b.shape}, Output: {scores_7b.shape}")
    print(f"7B Model - λ value: {scorer_7b.get_lambda():.4f}")

    # Test for 3B model dimensions
    scorer_3b = TransformerScorerWithRegisters(
        in_features=2048,
        hidden_dim=1024,
        num_registers=4
    )
    x_3b = torch.randn(1, 100, 2048)  # batch=1, tokens=100
    scores_3b = scorer_3b(x_3b)
    print(f"3B Model - Input: {x_3b.shape}, Output: {scores_3b.shape}")

    # Test gradient flow
    loss = scores_7b.sum()
    loss.backward()
    print(f"Registers gradient exists: {scorer_7b.registers.grad is not None}")
    print(f"Lambda gradient exists: {scorer_7b.lambda_param.grad is not None}")

    # Count parameters
    total_params = sum(p.numel() for p in scorer_7b.parameters())
    register_params = scorer_7b.registers.numel()
    print(f"Total parameters: {total_params:,}")
    print(f"Register parameters: {register_params:,}")

    print("\nAll tests passed!")
