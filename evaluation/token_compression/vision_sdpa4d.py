# Includes code adapted from Hugging Face Transformers Qwen2.5-VL (Apache-2.0).
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
"""
Opt-in 4D SDPA patch for the vendored Qwen2.5-VL vision tower.

The vendored (transformers 4.50) Qwen2_5_VLVisionSdpaAttention calls
F.scaled_dot_product_attention with 3D tensors (heads, seq, dim).  3D inputs
are ineligible for PyTorch's fused attention backends, so SDPA silently falls
back to the math path and materializes the full (heads, seq, seq) score
matrix: ~4.3GB per full-attention layer for a 2048-token image (8192
patches), which OOMs a 24GB card.  transformers 4.52.4 fixed this upstream by
switching to the standard 4D layout; this module ports exactly that call
(unsqueeze(0) / squeeze(0), mathematically identical) as a runtime patch so
the vendored file itself stays untouched and all historical FA2 protocol runs
remain byte-identical.

Activation: set SDPA_4D=1 in the environment (the eval wrapper checks it
before loading the model), or call apply_sdpa4d_patch() manually.
"""

import torch
import torch.nn.functional as F


def _sdpa4d_forward(
    self,
    hidden_states: torch.Tensor,
    cu_seqlens: torch.Tensor,
    rotary_pos_emb=None,
    position_embeddings=None,
) -> torch.Tensor:
    from qwen25vl.modeling_qwen2_5_vl import apply_rotary_pos_emb_vision

    seq_length = hidden_states.shape[0]
    q, k, v = self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    if position_embeddings is None:
        emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
        cos = emb.cos().float()
        sin = emb.sin().float()
    else:
        cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb_vision(q, k, cos, sin)

    attention_mask = torch.zeros([1, seq_length, seq_length], device=q.device, dtype=torch.bool)
    for i in range(1, len(cu_seqlens)):
        attention_mask[..., cu_seqlens[i - 1] : cu_seqlens[i], cu_seqlens[i - 1] : cu_seqlens[i]] = True
    q = q.transpose(0, 1)
    k = k.transpose(0, 1)
    v = v.transpose(0, 1)
    # 4D layout (1, heads, seq, dim) qualifies for the fused mem-efficient
    # backend (O(N) memory); identical arithmetic to the 3D math-path call.
    attn_output = F.scaled_dot_product_attention(
        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), attention_mask, dropout_p=0.0
    )
    attn_output = attn_output.squeeze(0).transpose(0, 1)
    attn_output = attn_output.reshape(seq_length, -1)
    attn_output = self.proj(attn_output)
    return attn_output


def apply_sdpa4d_patch():
    from qwen25vl.modeling_qwen2_5_vl import Qwen2_5_VLVisionSdpaAttention

    Qwen2_5_VLVisionSdpaAttention.forward = _sdpa4d_forward
    print("[protocol] vision SDPA patched to 4D fused-eligible layout (SDPA_4D=1)")
