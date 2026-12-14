"""
TransformerScorerWithRegistersEntropyGated: Learnable entropy-gated modulation

Evaluation-side scorer with forward_with_intermediates support.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLambdaPredictor(nn.Module):
    def __init__(
        self,
        in_features: int,
        num_registers: int = 4,
        hidden_dim: int = 256,
        init_scale: float = 0.01,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_registers),
        )
        self._init_weights(init_scale)

    def _init_weights(self, scale: float):
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=scale)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.mlp(x))


class TransformerScorerWithRegistersEntropyGated(nn.Module):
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
        entropy_scale: float = 5.0,
        entropy_bias: float = -2.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.lambda_hidden_dim = lambda_hidden_dim
        self.softmax_temperature = softmax_temperature

        self.registers = nn.Parameter(
            torch.randn(num_registers, in_features) * register_init_scale
        )
        self.lambda_predictor = AdaptiveLambdaPredictor(
            in_features=in_features,
            num_registers=num_registers,
            hidden_dim=lambda_hidden_dim,
            init_scale=lambda_init_scale,
        )
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        self.entropy_scale = nn.Parameter(torch.tensor(float(entropy_scale)))
        self.entropy_bias = nn.Parameter(torch.tensor(float(entropy_bias)))

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def _compute_gate(self, mean_i: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, n_tokens = mean_i.shape
        probs = F.softmax(mean_i.detach(), dim=-1)
        entropy = -(probs * (probs + 1e-12).log()).sum(dim=-1)
        max_entropy = math.log(max(n_tokens, 2))
        norm_entropy = (entropy / max_entropy).clamp(0.0, 1.0)
        gate = torch.sigmoid(self.entropy_scale * norm_entropy + self.entropy_bias)
        return gate.unsqueeze(-1), norm_entropy

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inter = self.forward_with_intermediates(x)
        return inter["scores"]

    def forward_with_intermediates(self, x: torch.Tensor) -> dict:
        bsz, _, _ = x.shape
        num_regs = self.num_registers

        regs = self.registers.unsqueeze(0).expand(bsz, -1, -1)
        combined = torch.cat([regs, x], dim=1)

        k = self.k_proj(combined)
        q = self.q_proj(combined)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)

        attn_from_images = attn_weights[:, num_regs:, :]
        attn_to_regs = attn_from_images[:, :, :num_regs]
        attn_to_images = attn_from_images[:, :, num_regs:]

        mean_i = attn_to_images.mean(dim=-1)
        reg_attn_norm = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)
        lambda_vals = self.lambda_predictor(x)
        modulation = (reg_attn_norm * lambda_vals).sum(dim=-1)

        gate, norm_entropy = self._compute_gate(mean_i)
        scores = mean_i * (1 + gate * modulation)

        return {
            "scores": scores,
            "mean_I": mean_i,
            "lambda_vals": lambda_vals,
            "modulation": modulation,
            "attn_to_regs": attn_to_regs,
            "reg_weights": reg_attn_norm,
            "gate": gate.squeeze(-1),
            "norm_entropy": norm_entropy,
        }

    def get_lambda_stats(self, x: torch.Tensor) -> dict:
        with torch.no_grad():
            inter = self.forward_with_intermediates(x)
            lambda_vals = inter["lambda_vals"]
            stats = {}
            for m in range(self.num_registers):
                vals = lambda_vals[:, :, m]
                stats[f"lambda_reg{m}_mean"] = vals.mean().item()
                stats[f"lambda_reg{m}_std"] = vals.std().item()
            stats["gate_mean"] = inter["gate"].mean().item()
            stats["entropy_mean"] = inter["norm_entropy"].mean().item()
            return stats


if __name__ == "__main__":
    print("Testing TransformerScorerWithRegistersEntropyGated...")
    scorer = TransformerScorerWithRegistersEntropyGated(
        in_features=3584,
        hidden_dim=1792,
        num_registers=4,
        lambda_hidden_dim=256,
    )
    x = torch.randn(2, 220, 3584)
    scores = scorer(x)
    print(f"Input: {x.shape}, Output: {scores.shape}")
    inter = scorer.forward_with_intermediates(x)
    print(f"Intermediates: {list(inter.keys())}")
    loss = scores.sum()
    loss.backward()
    print(f"Registers gradient exists: {scorer.registers.grad is not None}")
    print(f"Entropy scale grad exists: {scorer.entropy_scale.grad is not None}")
    print("All tests passed!")
