"""
GlobalTokenScorer: Classic Global-Token baseline for the register ablation.

This module replaces the learnable, content-INDEPENDENT register tokens of
TransformerScorerWithRegistersAdaptive with a single, content-DERIVED global
token, to answer the reviewer's question:

    "Do we really need content-independent learnable register anchors, or does
     a classic global token (global average pooling / attention pooling) work?"

Two classic global-token variants (both single-token, both content-derived):
  - 'gap':       g = mean(image tokens)                  (zero extra anchor params)
  - 'attn_pool': g = AttnPool(learnable query, images)   (CoCa / Q-Former-style)

Score formula (single-global-token reduction of the register multiplicative form):
    score[i] = Mean(I)[i] * (1 + lambda[i] * sigmoid(attn_to_g[i] / tau))

Why sigmoid instead of softmax:
  The register form is  score[i] = Mean(I)[i] * (1 + sum_m lambda[i,m] *
  softmax(attn_to_reg[i,:])[m]). With a SINGLE global token, the softmax over M
  registers degenerates to a constant 1 and the attention-to-global signal would
  vanish. We therefore use a sigmoid on the (absolute) attention-to-global as the
  natural single-token gate, keeping the modulation bounded in (-1, 1) and the
  per-token lambda gating fully analogous to the register design.

Author: ACM MM 2026 Submission (register ablation)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveLambdaPredictor(nn.Module):
    """Lightweight MLP predicting a per-token lambda gate (output dim = 1)."""

    def __init__(
        self,
        in_features: int,
        out_dim: int = 1,
        hidden_dim: int = 256,
        init_scale: float = 0.01,
    ):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )
        self._init_weights(init_scale)

    def _init_weights(self, scale: float):
        for module in self.mlp:
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=scale)
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D] -> lambda: [B, N, out_dim] in (-1, 1)."""
        return torch.tanh(self.mlp(x))


class GlobalTokenScorer(nn.Module):
    """
    Lightweight Transformer Scorer using a single classic global token instead
    of learnable register tokens.

    Args:
        in_features: Input feature dimension (3584 for 7B, 2048 for 3B)
        hidden_dim: Hidden dimension for K/Q projections
        global_token_type: 'gap' (global average pool) or 'attn_pool' (learnable
            single-query attention pooling, CoCa/Q-Former-style)
        lambda_hidden_dim: Hidden dim for the lambda predictor MLP
        init_scale: Near-zero init scale for the main K/Q projections (so the
            scorer starts close to the plain Mean(I) VisionSelector baseline)
        lambda_init_scale: Init scale for the lambda predictor (near-zero start)
        softmax_temperature: Temperature of the single-token sigmoid gate
        pool_init_scale: Init scale of the learnable pooling query (attn_pool only)
        modulation_scale: Global multiplier on the modulation term (for sweeps)
    """

    def __init__(
        self,
        in_features: int,
        hidden_dim: int = 1792,
        global_token_type: str = "gap",
        lambda_hidden_dim: int = 256,
        num_global_tokens: int = 1,
        init_scale: float = 0.0001,
        lambda_init_scale: float = 0.01,
        softmax_temperature: float = 1.0,
        pool_init_scale: float = 0.02,
        modulation_scale: float = 1.0,
    ):
        super().__init__()
        assert global_token_type in ("gap", "attn_pool"), (
            f"global_token_type must be 'gap' or 'attn_pool', got {global_token_type}"
        )
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.global_token_type = global_token_type
        self.lambda_hidden_dim = lambda_hidden_dim
        self.num_global_tokens = int(num_global_tokens)
        if self.num_global_tokens < 1:
            raise ValueError("num_global_tokens must be >= 1")
        self.softmax_temperature = softmax_temperature
        self.pool_init_scale = pool_init_scale
        self.modulation_scale = modulation_scale

        self.lambda_predictor = AdaptiveLambdaPredictor(
            in_features=in_features,
            out_dim=self.num_global_tokens,
            hidden_dim=lambda_hidden_dim,
            init_scale=lambda_init_scale,
        )

        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)

        # Attention-pooling head (CoCa/Q-Former-style): a single learnable query
        # produces a content-derived global token as a convex combination of the
        # image tokens. This is NOT a register: the query is only a "reader", and
        # the global token itself is derived from the current image content.
        if global_token_type == "attn_pool":
            self.pool_k_proj = nn.Linear(in_features, hidden_dim)
            self.pool_query = nn.Parameter(
                torch.randn(self.num_global_tokens, hidden_dim) * pool_init_scale
            )

        self._init_near_zero(init_scale)

    def _init_near_zero(self, scale: float = 0.0001):
        nn.init.normal_(self.k_proj.weight, std=scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=scale)
        nn.init.zeros_(self.q_proj.bias)

    def _global_token(self, x: torch.Tensor) -> torch.Tensor:
        """Compute content-derived global tokens. x: [B, N, D] -> [B, M, D]."""
        if self.global_token_type == "gap":
            return x.mean(dim=1, keepdim=True).expand(
                -1, self.num_global_tokens, -1
            )
        # attn_pool
        pool_k = self.pool_k_proj(x)  # [B, N, H]
        pool_attn = torch.matmul(
            self.pool_query.unsqueeze(0), pool_k.transpose(-2, -1)
        ) / (self.hidden_dim ** 0.5)  # [B, 1, N]
        pool_w = F.softmax(pool_attn, dim=-1)  # [B, 1, N]
        return torch.matmul(pool_w, x)  # [B, 1, D]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [B, N, D] -> importance scores [B, N]."""
        B, N, D = x.shape

        M = self.num_global_tokens
        g = self._global_token(x)             # [B, M, D]
        combined = torch.cat([g, x], dim=1)   # [B, M+N, D]

        k = self.k_proj(combined)             # [B, M+N, H]
        q = self.q_proj(combined)             # [B, M+N, H]

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)

        attn_from_images = attn_weights[:, M:, :]   # [B, N, M+N]
        attn_to_g = attn_from_images[:, :, :M]      # [B, N, M]
        attn_to_images = attn_from_images[:, :, M:]  # [B, N, N]

        mean_I = attn_to_images.mean(dim=-1)         # [B, N]

        lambda_all = self.lambda_predictor(x)         # [B, N, M] in (-1,1)
        if M == 1:
            # Preserve the exact M=1 checkpoint behavior.
            g_gate = torch.sigmoid(
                attn_to_g.squeeze(-1) / self.softmax_temperature
            )
            lambda_val = lambda_all.squeeze(-1)
            modulation = lambda_val * g_gate
        else:
            # M>1 uses the exact register scorer aggregation.
            g_gate = F.softmax(
                attn_to_g / self.softmax_temperature, dim=-1
            )
            lambda_val = lambda_all
            modulation = (lambda_val * g_gate).sum(dim=-1)
        scores = mean_I * (1 + self.modulation_scale * modulation)
        return scores

    def forward_with_intermediates(self, x: torch.Tensor) -> dict:
        """Return intermediate variables for visualization/analysis."""
        B, N, D = x.shape
        M = self.num_global_tokens
        g = self._global_token(x)
        combined = torch.cat([g, x], dim=1)
        k = self.k_proj(combined)
        q = self.q_proj(combined)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        attn_from_images = attn_weights[:, M:, :]
        attn_to_g_all = attn_from_images[:, :, :M]
        attn_to_images = attn_from_images[:, :, M:]
        mean_I = attn_to_images.mean(dim=-1)
        lambda_all = self.lambda_predictor(x)
        if M == 1:
            attn_to_g = attn_to_g_all.squeeze(-1)
            g_gate = torch.sigmoid(attn_to_g / self.softmax_temperature)
            lambda_val = lambda_all.squeeze(-1)
            modulation = lambda_val * g_gate
        else:
            attn_to_g = attn_to_g_all
            g_gate = F.softmax(
                attn_to_g / self.softmax_temperature, dim=-1
            )
            lambda_val = lambda_all
            modulation = (lambda_val * g_gate).sum(dim=-1)
        scores = mean_I * (1 + self.modulation_scale * modulation)
        return {
            "scores": scores,
            "mean_I": mean_I,
            "lambda_val": lambda_val,
            "g_gate": g_gate,
            "attn_to_g": attn_to_g,
            "modulation": modulation,
            "modulation_scale": self.modulation_scale,
            "global_token": g,
        }

    def get_lambda_stats(self, x: torch.Tensor) -> dict:
        with torch.no_grad():
            lambda_val = self.lambda_predictor(x)
            return {
                "lambda_mean": lambda_val.mean().item(),
                "lambda_std": lambda_val.std().item(),
            }

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"hidden_dim={self.hidden_dim}, "
            f"global_token_type={self.global_token_type}, "
            f"num_global_tokens={self.num_global_tokens}, "
            f"lambda_hidden_dim={self.lambda_hidden_dim}, "
            f"softmax_temperature={self.softmax_temperature}, "
            f"modulation_scale={self.modulation_scale}"
        )


if __name__ == "__main__":
    print("Testing GlobalTokenScorer (GAP and Attention-Pooling variants)...")

    for gt_type in ("gap", "attn_pool"):
        print(f"\n===== global_token_type = {gt_type} =====")
        scorer_7b = GlobalTokenScorer(
            in_features=3584,
            hidden_dim=1792,
            global_token_type=gt_type,
            lambda_hidden_dim=256,
            softmax_temperature=1.5,
        )
        x_7b = torch.randn(2, 220, 3584)
        scores_7b = scorer_7b(x_7b)
        print(f"7B - Input: {tuple(x_7b.shape)}, Output: {tuple(scores_7b.shape)}")
        assert scores_7b.shape == (2, 220)

        lstats = scorer_7b.get_lambda_stats(x_7b)
        print(f"7B - lambda stats: {lstats}")

        inter = scorer_7b.forward_with_intermediates(x_7b)
        print(f"7B - g_gate mean={inter['g_gate'].mean().item():.4f}, "
              f"modulation mean={inter['modulation'].mean().item():.4f}")

        loss = scores_7b.sum()
        loss.backward()
        print(f"k_proj grad exists: {scorer_7b.k_proj.weight.grad is not None}")
        print(f"lambda_predictor grad exists: "
              f"{scorer_7b.lambda_predictor.mlp[0].weight.grad is not None}")
        if gt_type == "attn_pool":
            print(f"pool_query grad exists: {scorer_7b.pool_query.grad is not None}")

        total_params = sum(p.numel() for p in scorer_7b.parameters())
        lambda_params = sum(p.numel() for p in scorer_7b.lambda_predictor.parameters())
        print(f"Total params: {total_params:,} | lambda params: {lambda_params:,}")

    # 3B sanity
    scorer_3b = GlobalTokenScorer(
        in_features=2048, hidden_dim=1024, global_token_type="attn_pool", lambda_hidden_dim=128
    )
    x_3b = torch.randn(1, 100, 2048)
    print(f"\n3B - Output: {tuple(scorer_3b(x_3b).shape)}")

    print("\nAll tests passed!")
