"""
Register-Guided Context Scoring: training forward functions for LLaVA-OneVision-1.5.

1. Differentiable Top-K (sigmoid-based threshold search) gives a soft mask during training
2. The scorer combines the base score with register-guided multiplicative modulation
3. A constraint loss between the soft and hard masks bridges training and inference
"""

from transformers.cache_utils import DynamicCache
import torch.nn.functional as F
import torch
from torch import vmap
from torch.func import grad
from torch.autograd import Function
from typing import Any, Dict, List, Optional, Tuple, Union
from llavaonevision1_5.modeling_llavaonevision1_5 import (
    LLaVAOneVision1_5_ModelOutputWithPast,
    LLaVAOneVision1_5_CausalLMOutputWithPast
)
from transformers.utils import auto_docstring, can_return_tuple, is_torch_flex_attn_available, is_torchdynamo_compiling, logging


# ============================================================================
# Differentiable Top-K
# ============================================================================

sigmoid = torch.sigmoid
sigmoid_grad = vmap(vmap(grad(sigmoid)))


class TopK(Function):
    """Differentiable Top-K selection using sigmoid-based threshold finding."""

    @staticmethod
    def forward(ctx, xs, k):
        ts, ps = _find_ts(xs, k)
        ctx.save_for_backward(xs, ts)
        return ps

    @staticmethod
    def backward(ctx, grad_output):
        # Compute vjp, that is grad_output.T @ J.
        xs, ts = ctx.saved_tensors
        # Let v = sigmoid'(x + t)
        v = sigmoid_grad(xs + ts)
        s = v.sum(dim=1, keepdims=True)
        # Jacobian is -vv.T/s + diag(v)
        uv = grad_output * v
        t1 = - uv.sum(dim=1, keepdims=True) * v / s
        return t1 + uv, None


@torch.no_grad()
def _find_ts(xs, k):
    """Binary search to find threshold t such that sum(sigmoid(xs + t)) ≈ k."""
    b, n = xs.shape
    assert 0 < k < n
    # Lo should be small enough that all sigmoids are in the 0 area.
    # Similarly Hi is large enough that all are in their 1 area.
    lo = -xs.max(dim=1, keepdims=True).values - 10
    hi = -xs.min(dim=1, keepdims=True).values + 10
    for _ in range(64):
        mid = (hi + lo) / 2
        mask = sigmoid(xs + mid).sum(dim=1) < k
        lo[mask] = mid[mask]
        hi[~mask] = mid[~mask]
    ts = (lo + hi) / 2
    return ts, sigmoid(xs + ts)


topk = TopK.apply


# ============================================================================
# Vision tower forward for training
# ============================================================================

def llavaov15_vision_tower_forward_register_guided(
    self,
    hidden_states: torch.Tensor,
    grid_thw: torch.Tensor,
    is_verifying: bool = False
) -> torch.Tensor:
    """
    Vision tower forward with the register-guided scorer.
    (LLaVA-OneVision-1.5 Architecture: RiceTransformerPretrainedModel)
    
    Args:
        hidden_states: Raw pixel values [seq_len, hidden_size]
        grid_thw: Temporal, height, width for each image [num_images, 3]
        is_verifying: If True, return pre-merger hidden states
    
    Returns:
        hidden_states_new: Soft-masked hidden states
        img_mask: Soft mask for visual tokens [N]
        constraint_img_mask: Hard mask for constraint loss [N]
    """
    # ========== Original ViT Processing (LLaVA-OV-1.5 specific) ==========
    hidden_states = self.patch_embed(hidden_states)
    rotary_pos_emb = self.rot_pos_emb(grid_thw)
    img_feats = hidden_states.shape[0]

    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)
    cu = cu_seqlens.to(torch.long)
    num_segments = cu.numel() - 1
    cls_token = self.class_embedding.to(hidden_states.dtype).unsqueeze(0)

    # Prepend CLS token to each segment
    total_patches = cu[-1].item()
    new_total = total_patches + num_segments
    D = hidden_states.size(-1)
    new_hidden = hidden_states.new_empty((new_total, D))
    new_rotary_pos_emb = rotary_pos_emb.new_empty((new_total, rotary_pos_emb.shape[-1]))

    write_ptr = 0
    new_cu = [0]
    for i in range(1, num_segments + 1):
        seg_start = cu[i-1].item()
        seg_end = cu[i].item()
        seg_len = seg_end - seg_start
        new_hidden[write_ptr] = cls_token
        new_rotary_pos_emb[write_ptr] = self.class_pos_emb
        new_hidden[write_ptr + 1: write_ptr + 1 + seg_len] = hidden_states[seg_start:seg_end]
        new_rotary_pos_emb[write_ptr + 1: write_ptr + 1 + seg_len] = rotary_pos_emb[seg_start:seg_end]
        write_ptr += 1 + seg_len
        new_cu.append(write_ptr)

    hidden_states = new_hidden
    cu_seqlens = torch.tensor(new_cu, device=hidden_states.device, dtype=torch.int32)
    rotary_pos_emb = new_rotary_pos_emb

    hidden_states = self.pre_layernorm(hidden_states)

    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    for blk in self.blocks:
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=position_embeddings)

    # Remove CLS tokens from output
    new_hidden = hidden_states.new_empty((img_feats, D))
    for i in range(1, num_segments + 1):
        seg_start = cu[i-1].item()
        seg_end = cu[i].item()
        new_hidden[seg_start:seg_end] = hidden_states[seg_start+1:seg_end+1]
    hidden_states = new_hidden

    if is_verifying:
        return hidden_states

    hidden_states = self.merger(hidden_states)

    # ========== Register-Guided Context Scoring ==========
    hidden_states_unsqueezed = hidden_states.unsqueeze(0)  # [1, N, D]

    # Importance scores from the register-guided scorer
    learned_scores = self.importance_scorer(hidden_states_unsqueezed).squeeze(0)  # [N]

    # Calculate number of tokens to keep
    total_tokens = learned_scores.shape[0]
    k = int(total_tokens * self.budgets)

    # Differentiable Top-K for soft mask (training)
    img_mask = topk(learned_scores.unsqueeze(0), k).squeeze(0)  # [N]


    # Apply soft mask to hidden states
    img_mask_expanded = img_mask.unsqueeze(1).expand(-1, hidden_states_unsqueezed.shape[-1])  # [N, D]
    hidden_states_new = img_mask_expanded * hidden_states  # [N, D]
    hidden_states_new = hidden_states_new.type(hidden_states.dtype)

    # Generate hard mask for constraint loss (no gradient)
    with torch.no_grad():
        constraint_topk_indices = learned_scores.topk(k, dim=0).indices
        constraint_img_mask = torch.zeros_like(learned_scores, device=learned_scores.device)
        constraint_img_mask.scatter_(dim=-1, index=constraint_topk_indices, value=1.0)

    return hidden_states_new, img_mask, constraint_img_mask


# ============================================================================
# VL model forward for training
# ============================================================================

def llavaov15_vlmodel_forward_register_guided(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, LLaVAOneVision1_5_ModelOutputWithPast]:
    """
    LLaVAOneVision1_5_Model forward with the register-guided scorer.
    Passes img_mask and constraint_img_mask through for constraint loss computation.
    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    img_mask = None
    constraint_img_mask = None

    if inputs_embeds is None:
        inputs_embeds = self.get_input_embeddings()(input_ids)
        if pixel_values is not None:
            # Get soft-masked image embeddings + masks
            image_embeds, img_mask, constraint_img_mask = self.get_image_features(pixel_values, image_grid_thw)
            n_image_tokens = (input_ids == self.config.image_token_id).sum().item()
            n_image_features = image_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_image_tokens != n_image_features:
                raise ValueError(
                    f"Image features and image tokens do not match: tokens: {n_image_tokens}, features {n_image_features}"
                )
            image_mask = (
                (input_ids == self.config.image_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            image_embeds = image_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(image_mask, image_embeds)

        if pixel_values_videos is not None:
            video_embeds = self.get_video_features(pixel_values_videos, video_grid_thw)
            n_video_tokens = (input_ids == self.config.video_token_id).sum().item()
            n_video_features = video_embeds.shape[0]
            if not is_torchdynamo_compiling() and n_video_tokens != n_video_features:
                raise ValueError(
                    f"Video features and video tokens do not match: tokens: {n_video_tokens}, features {n_video_features}"
                )
            video_mask = (
                (input_ids == self.config.video_token_id)
                .unsqueeze(-1)
                .expand_as(inputs_embeds)
                .to(inputs_embeds.device)
            )
            video_embeds = video_embeds.to(inputs_embeds.device, inputs_embeds.dtype)
            inputs_embeds = inputs_embeds.masked_scatter(video_mask, video_embeds)

        if attention_mask is not None:
            attention_mask = attention_mask.to(inputs_embeds.device)

    if use_cache and past_key_values is None:
        past_key_values = DynamicCache()

    if cache_position is None:
        past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
        )

    if position_ids is None:
        position_ids = cache_position.unsqueeze(0)

    outputs = self.language_model(
        input_ids=None,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=True,
        cache_position=cache_position,
    )

    output = LLaVAOneVision1_5_ModelOutputWithPast(
        last_hidden_state=outputs.last_hidden_state,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=self.rope_deltas,
    )
    return output if return_dict else output.to_tuple(), img_mask, constraint_img_mask


# ============================================================================
# Generation forward for training
# ============================================================================

def llavaov15_generation_forward_register_guided(
    self,
    input_ids: torch.LongTensor = None,
    attention_mask: Optional[torch.Tensor] = None,
    position_ids: Optional[torch.LongTensor] = None,
    past_key_values: Optional[List[torch.FloatTensor]] = None,
    inputs_embeds: Optional[torch.FloatTensor] = None,
    labels: Optional[torch.LongTensor] = None,
    use_cache: Optional[bool] = None,
    output_attentions: Optional[bool] = None,
    output_hidden_states: Optional[bool] = None,
    return_dict: Optional[bool] = None,
    pixel_values: Optional[torch.Tensor] = None,
    pixel_values_videos: Optional[torch.FloatTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    rope_deltas: Optional[torch.LongTensor] = None,
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, LLaVAOneVision1_5_CausalLMOutputWithPast]:
    """
    Training forward with the register-guided scorer.
    
    Includes constraint loss for bridging soft training and hard inference.
    """
    output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
    output_hidden_states = (
        output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
    )
    return_dict = return_dict if return_dict is not None else self.config.use_return_dict

    outputs, img_mask, constraint_img_mask = self.model(
        input_ids=input_ids,
        pixel_values=pixel_values,
        pixel_values_videos=pixel_values_videos,
        image_grid_thw=image_grid_thw,
        video_grid_thw=video_grid_thw,
        position_ids=position_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        inputs_embeds=inputs_embeds,
        use_cache=use_cache,
        output_attentions=output_attentions,
        output_hidden_states=output_hidden_states,
        return_dict=return_dict,
        cache_position=cache_position,
    )

    hidden_states = outputs[0]
    logits = self.lm_head(hidden_states)

    loss = None
    if labels is not None:
        loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size)

        # ========== Constraint Loss for Soft-Hard Gap ==========
        if pixel_values is not None and img_mask is not None:
            with torch.amp.autocast('cuda', enabled=False):
                img_mask_safe = img_mask.float().clamp(1e-6, 1.0 - 1e-6)
                constraint_img_mask_safe = constraint_img_mask.float()
                constraint_loss = F.binary_cross_entropy(img_mask_safe, constraint_img_mask_safe)
            loss += self.regularization_weight * constraint_loss

    return LLaVAOneVision1_5_CausalLMOutputWithPast(
        loss=loss,
        logits=logits,
        past_key_values=outputs.past_key_values,
        hidden_states=outputs.hidden_states,
        attentions=outputs.attentions,
        rope_deltas=outputs.rope_deltas,
    )
