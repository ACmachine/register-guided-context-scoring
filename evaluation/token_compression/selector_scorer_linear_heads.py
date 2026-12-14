"""Register-free anchor controls for the register scorer (AAAI-27 rebuttal, reviewer 5Azi Q2).

Because register embeddings never depend on the image, the register signal
g_{i,m} = (z_i W_q + b_q)(r_m W_k + b_k)^T / sqrt(d) is a linear head on z_i. These two variants
replace the registers while keeping the base score, the per-token gating, the softmax over
anchors and the bounded multiplicative modulation of TransformerScorerWithRegistersAdaptive:

* ``linear_untied``: g_{i,m} = z_i . v_m / sqrt(d) with free v_m in R^D, untied from W_q.
* ``linear_tied``:   g_{i,m} = (z_i W_q + b_q) . k_m / sqrt(d) with free keys k_m in R^d, i.e. the
  register model with r_m W_k + b_k replaced by a directly learned key. It starts exactly at the
  register model's initial keys, so with the same seed both scorers agree at initialization.

The same file lives in qwen-evaluation/token_compression/ for inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .selector_scorer_registers_adaptive import AdaptiveLambdaPredictor
except ImportError:  # executed as a plain script
    from selector_scorer_registers_adaptive import AdaptiveLambdaPredictor

ANCHOR_TYPES = ("linear_untied", "linear_tied")


class TransformerScorerLinearHeads(nn.Module):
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
        anchor_type: str = "linear_untied",
        modulation_scale: float = 1.0,
        mask_register: int = -1,
    ):
        super().__init__()
        if anchor_type not in ANCHOR_TYPES:
            raise ValueError(f"anchor_type must be one of {ANCHOR_TYPES}, got {anchor_type!r}")
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_registers = num_registers
        self.lambda_hidden_dim = lambda_hidden_dim
        self.softmax_temperature = softmax_temperature
        self.anchor_type = anchor_type
        self.modulation_scale = modulation_scale
        self.mask_register = mask_register

        # Draw in the register scorer's order (registers, lambda MLP, K/Q) so a given seed gives the
        # same lambda MLP and projections as TransformerScorerWithRegistersAdaptive.
        initial_registers = torch.randn(num_registers, in_features) * register_init_scale
        self.lambda_predictor = AdaptiveLambdaPredictor(
            in_features=in_features,
            num_registers=num_registers,
            hidden_dim=lambda_hidden_dim,
            init_scale=lambda_init_scale,
        )
        self.k_proj = nn.Linear(in_features, hidden_dim)
        self.q_proj = nn.Linear(in_features, hidden_dim)
        nn.init.normal_(self.k_proj.weight, std=init_scale)
        nn.init.zeros_(self.k_proj.bias)
        nn.init.normal_(self.q_proj.weight, std=init_scale)
        nn.init.zeros_(self.q_proj.bias)

        if anchor_type == "linear_untied":
            self.anchor_heads = nn.Parameter(torch.randn(num_registers, in_features) * init_scale)
        else:
            with torch.no_grad():
                initial_keys = self.k_proj(initial_registers)
            self.anchor_keys = nn.Parameter(initial_keys.clone())

    def _anchor_logits(self, x: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        if self.anchor_type == "linear_untied":
            return torch.matmul(x, self.anchor_heads.t()) / (self.hidden_dim ** 0.5)
        return torch.matmul(q, self.anchor_keys.t()) / (self.hidden_dim ** 0.5)

    def _compute(self, x: torch.Tensor) -> dict:
        k = self.k_proj(x)
        q = self.q_proj(x)
        attn_to_images = torch.matmul(q, k.transpose(-2, -1)) / (self.hidden_dim ** 0.5)
        mean_I = attn_to_images.mean(dim=-1)

        attn_to_anchors = self._anchor_logits(x, q)
        weights = F.softmax(attn_to_anchors / self.softmax_temperature, dim=-1)
        lambda_vals = self.lambda_predictor(x)
        if 0 <= self.mask_register < self.num_registers:
            lambda_vals = lambda_vals.clone()
            lambda_vals[:, :, self.mask_register] = 0.0
        modulation = (weights * lambda_vals).sum(dim=-1)
        scores = mean_I * (1 + self.modulation_scale * modulation)
        return {
            "scores": scores,
            "mean_I": mean_I,
            "lambda_vals": lambda_vals,
            "modulation": modulation,
            "modulation_scale": self.modulation_scale,
            "attn_to_regs": attn_to_anchors,
            "reg_weights": weights,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self._compute(x)["scores"]

    def forward_with_intermediates(self, x: torch.Tensor) -> dict:
        return self._compute(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, hidden_dim={self.hidden_dim}, "
            f"num_registers={self.num_registers}, anchor_type={self.anchor_type}, "
            f"softmax_temperature={self.softmax_temperature}, mask_register={self.mask_register}"
        )


def _self_test() -> None:
    from selector_scorer_registers_adaptive import TransformerScorerWithRegistersAdaptive

    D, d, M, N = 64, 32, 4, 50
    torch.manual_seed(7)
    reference = TransformerScorerWithRegistersAdaptive(
        in_features=D, hidden_dim=d, num_registers=M, lambda_hidden_dim=16, softmax_temperature=1.5
    )
    torch.manual_seed(7)
    tied = TransformerScorerLinearHeads(
        in_features=D, hidden_dim=d, num_registers=M, lambda_hidden_dim=16, softmax_temperature=1.5,
        anchor_type="linear_tied",
    )
    x = torch.randn(2, N, D)
    assert torch.allclose(reference(x), tied(x), atol=1e-6), "tied variant must match registers at init"

    # Larger projections so the anchor signal is not negligible, then compare again.
    with torch.no_grad():
        for module in (reference, tied):
            module.k_proj.weight.normal_(std=0.2, generator=torch.Generator().manual_seed(1))
            module.q_proj.weight.normal_(std=0.2, generator=torch.Generator().manual_seed(2))
        tied.anchor_keys.copy_(reference.k_proj(reference.registers))
    assert torch.allclose(reference(x), tied(x), atol=1e-5), "tied keys r W_k + b reproduce registers"

    torch.manual_seed(7)
    untied = TransformerScorerLinearHeads(
        in_features=D, hidden_dim=d, num_registers=M, lambda_hidden_dim=16, anchor_type="linear_untied"
    )
    weights = untied.forward_with_intermediates(x)["reg_weights"]
    assert torch.allclose(weights, torch.full_like(weights, 1.0 / M), atol=1e-3), "untied starts near uniform"
    untied(x).sum().backward()
    assert untied.anchor_heads.grad is not None and untied.anchor_heads.grad.abs().sum() > 0
    assert not hasattr(untied, "registers") and not hasattr(tied, "registers")

    untied.mask_register = 1
    lam = untied.forward_with_intermediates(x)["lambda_vals"]
    assert torch.all(lam[:, :, 1] == 0)
    print("selector_scorer_linear_heads self-test passed (5 checks)")


if __name__ == "__main__":
    _self_test()
