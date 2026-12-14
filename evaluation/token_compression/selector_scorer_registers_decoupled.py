"""
TransformerScorerWithRegistersDecoupled: Decoupled Q/K for register interaction

Evaluation-side scorer with forward_with_intermediates support.
"""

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
        return torch.tanh(self.mlp(x))  # [B, N, M]


class TransformerScorerWithRegistersDecoupled(nn.Module):
    """
    Decoupled scorer:
    - Image self-attention in shared image space -> mean_I
    - Image->register attention in independent register space
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 1792,
        num_registers: int = 4,
        lambda_hidden_dim: int = 256,
        reg_hidden_dim: int = 256,
        init_scale: float = 0.0001,
        register_init_scale: float = 0.5,
        lambda_init_scale: float = 0.01,
        softmax_temperature: float = 1.0,
    ):
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.lambda_hidden_dim = lambda_hidden_dim
        self.reg_hidden_dim = reg_hidden_dim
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

        # Image self-attention space
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        # Register interaction space (decoupled)
        self.k_proj_reg = nn.Linear(in_features, reg_hidden_dim)
        self.q_proj_reg = nn.Linear(in_features, reg_hidden_dim)

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)
        nn.init.normal_(self.k_proj_reg.weight, std=scale)
        nn.init.zeros_(self.k_proj_reg.bias)
        nn.init.normal_(self.q_proj_reg.weight, std=scale)
        nn.init.zeros_(self.q_proj_reg.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, _, _ = x.shape
        regs = self.registers.unsqueeze(0).expand(bsz, -1, -1)  # [B, M, D]

        # Path 1: image self-attention
        k_img = self.k_proj(x)  # [B, N, hidden_dim]
        q_img = self.q_proj(x)  # [B, N, hidden_dim]
        attn_to_images = torch.matmul(q_img, k_img.transpose(-2, -1)) / (self.hidden_dim ** 0.5)  # [B, N, N]
        mean_i = attn_to_images.mean(dim=-1)  # [B, N]

        # Path 2: image->register attention (decoupled)
        q_reg = self.q_proj_reg(x)  # [B, N, reg_hidden_dim]
        k_reg = self.k_proj_reg(regs)  # [B, M, reg_hidden_dim]
        attn_to_regs = torch.matmul(q_reg, k_reg.transpose(-2, -1)) / (self.reg_hidden_dim ** 0.5)  # [B, N, M]

        reg_attn_norm = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)  # [B, N, M]
        lambda_vals = self.lambda_predictor(x)  # [B, N, M]
        modulation = (reg_attn_norm * lambda_vals).sum(dim=-1)  # [B, N]
        scores = mean_i * (1 + modulation)
        return scores

    def forward_with_intermediates(self, x: torch.Tensor) -> dict:
        bsz, _, _ = x.shape
        regs = self.registers.unsqueeze(0).expand(bsz, -1, -1)

        k_img = self.k_proj(x)
        q_img = self.q_proj(x)
        attn_to_images = torch.matmul(q_img, k_img.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        mean_i = attn_to_images.mean(dim=-1)

        q_reg = self.q_proj_reg(x)
        k_reg = self.k_proj_reg(regs)
        attn_to_regs = torch.matmul(q_reg, k_reg.transpose(-2, -1)) / (self.reg_hidden_dim ** 0.5)

        reg_attn_norm = F.softmax(attn_to_regs / self.softmax_temperature, dim=-1)
        lambda_vals = self.lambda_predictor(x)
        modulation = (reg_attn_norm * lambda_vals).sum(dim=-1)
        scores = mean_i * (1 + modulation)

        return {
            "scores": scores,
            "mean_I": mean_i,
            "lambda_vals": lambda_vals,
            "modulation": modulation,
            "attn_to_regs": attn_to_regs,
            "reg_weights": reg_attn_norm,
        }

    def get_lambda_stats(self, x: torch.Tensor) -> dict:
        with torch.no_grad():
            lambda_vals = self.lambda_predictor(x)
            stats = {}
            for m in range(self.num_registers):
                vals = lambda_vals[:, :, m]
                stats[f"lambda_reg{m}_mean"] = vals.mean().item()
                stats[f"lambda_reg{m}_std"] = vals.std().item()
            return stats

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"hidden_dim={self.hidden_dim}, "
            f"num_registers={self.num_registers}, "
            f"lambda_hidden_dim={self.lambda_hidden_dim}, "
            f"reg_hidden_dim={self.reg_hidden_dim}, "
            f"softmax_temperature={self.softmax_temperature}"
        )


if __name__ == "__main__":
    print("Testing TransformerScorerWithRegistersDecoupled...")
    scorer_7b = TransformerScorerWithRegistersDecoupled(
        in_features=3584,
        hidden_dim=1792,
        num_registers=4,
        lambda_hidden_dim=256,
        reg_hidden_dim=256,
    )
    x_7b = torch.randn(2, 220, 3584)
    scores_7b = scorer_7b(x_7b)
    print(f"7B Model - Input: {x_7b.shape}, Output: {scores_7b.shape}")

    inter = scorer_7b.forward_with_intermediates(x_7b)
    print(f"Intermediates: {list(inter.keys())}")

    loss = scores_7b.sum()
    loss.backward()
    print(f"Registers gradient exists: {scorer_7b.registers.grad is not None}")
    print(f"Lambda predictor gradient exists: {scorer_7b.lambda_predictor.mlp[0].weight.grad is not None}")
    print("All tests passed!")
