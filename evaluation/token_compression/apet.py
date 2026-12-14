# Includes code adapted from ApET (MIT) and Transformers (Apache-2.0), see THIRD_PARTY_NOTICES.md.
"""ApET token compression for the local Qwen2.5-VL fork.

This module reimplements the Qwen path released with:
  ApET: Approximation-Error Guided Token Compression for Efficient VLMs
  (CVPR 2026).

The public ApET scripts configure two compression stages (0.300 at the
vision-tower output and 0.333 after LLM layer 14 for a final 10% budget),
but the released Qwen model has the layer-14 block commented out.  We
restore the intended two-stage path and expose both ratios through the
monkeypatch configuration.
"""

from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast


def farthest_point_sampling(features: torch.Tensor, num_points: int) -> torch.Tensor:
    """Return FPS indices for ``features`` shaped [N, D].

    The random initial point follows the official ApET implementation.
    Reproducibility is therefore controlled by the process-level torch seed.
    """

    if features.ndim != 2:
        raise ValueError(f"Expected [N, D] features, got {tuple(features.shape)}")

    num_tokens = features.shape[0]
    num_points = max(1, min(int(num_points), num_tokens))
    centroids = torch.zeros(num_points, dtype=torch.long, device=features.device)
    min_distances = torch.full(
        (num_tokens,), float("inf"), dtype=torch.float32, device=features.device
    )
    farthest = torch.randint(0, num_tokens, (1,), device=features.device).item()
    features_fp32 = features.float()

    for index in range(num_points):
        centroids[index] = farthest
        centroid = features_fp32[farthest].unsqueeze(0)
        distances = ((features_fp32 - centroid) ** 2).sum(dim=-1)
        min_distances = torch.minimum(min_distances, distances)
        farthest = int(min_distances.argmax().item())

    return centroids


def _merge_dropped_tokens(
    features: torch.Tensor,
    selected_indices: torch.Tensor,
    protected_tail: int,
) -> torch.Tensor:
    """Merge dropped tokens into selected tokens as in the ApET release.

    ApET reserves the last ``protected_tail`` entries of the unsorted top-k
    list for the FPS basis blend.  Remaining selected tokens receive dropped
    tokens by nearest-neighbour cosine assignment and are averaged.
    """

    num_tokens, hidden_dim = features.shape
    protected_tail = min(int(protected_tail), selected_indices.numel())
    merge_indices = (
        selected_indices[:-protected_tail]
        if protected_tail > 0
        else selected_indices
    )
    if merge_indices.numel() == 0:
        return features

    selected_mask = torch.zeros(num_tokens, dtype=torch.bool, device=features.device)
    selected_mask[selected_indices] = True
    dropped_tokens = features[~selected_mask]
    if dropped_tokens.shape[0] == 0:
        return features

    retained_tokens = features[merge_indices]

    # The released ApET implementation broadcasts to
    # [num_dropped, num_retained, hidden_dim] here.  For native-resolution
    # Qwen inputs this temporary can require tens of GiB.  Normalized matrix
    # multiplication is mathematically equivalent to pairwise cosine
    # similarity; chunking bounds peak memory without changing assignments.
    nearest_chunks = []
    chunk_size = 512
    with torch.autocast(device_type=features.device.type, enabled=False):
        retained_normalized = F.normalize(retained_tokens.float(), dim=-1)
        for dropped_chunk in dropped_tokens.split(chunk_size, dim=0):
            dropped_normalized = F.normalize(dropped_chunk.float(), dim=-1)
            similarities = dropped_normalized @ retained_normalized.transpose(0, 1)
            nearest_chunks.append(similarities.argmax(dim=1))
    nearest_indices = torch.cat(nearest_chunks, dim=0)

    merged = retained_tokens.clone()
    merged.scatter_add_(
        0,
        nearest_indices.unsqueeze(-1).expand(-1, hidden_dim),
        dropped_tokens,
    )
    merge_count = torch.ones(
        retained_tokens.shape[0], dtype=merged.dtype, device=features.device
    )
    merge_count.scatter_add_(
        0,
        nearest_indices,
        torch.ones_like(nearest_indices, dtype=merged.dtype),
    )
    merged = merged / merge_count.unsqueeze(-1)

    output = features.clone()
    output[merge_indices] = merged
    return output


def apet_select_and_merge(
    features: torch.Tensor,
    num_keep_tokens: int,
    basis_token_num: int = 10,
    ridge: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select tokens by ApET approximation error and merge dropped tokens.

    Args:
        features: Visual features shaped [N, D].
        num_keep_tokens: Number of visual tokens to retain.
        basis_token_num: FPS basis size (M=10 in the paper).
        ridge: Diagonal regularizer used by the linear reconstruction.

    Returns:
        ``(selected_features, sorted_indices)``.
    """

    if features.ndim != 2:
        raise ValueError(f"Expected [N, D] features, got {tuple(features.shape)}")

    num_tokens = features.shape[0]
    if num_tokens == 0:
        raise ValueError("ApET received an empty visual sequence")

    num_keep_tokens = max(1, min(int(num_keep_tokens), num_tokens))
    if num_keep_tokens == num_tokens:
        indices = torch.arange(num_tokens, device=features.device)
        return features, indices

    basis_token_num = max(
        1, min(int(basis_token_num), num_keep_tokens, num_tokens)
    )
    basis_indices = farthest_point_sampling(features, basis_token_num)

    # accelerate wraps model.forward in BF16 autocast.  CUDA's LU solver does
    # not support BF16, and autocast would otherwise downcast the matmuls even
    # after ``features.float()``.  Keep this tiny reconstruction system in FP32.
    with torch.autocast(device_type=features.device.type, enabled=False):
        features_fp32 = features.float()
        basis_features = features_fp32[basis_indices]
        gram = basis_features @ basis_features.transpose(0, 1)
        gram.diagonal().add_(float(ridge))
        rhs = basis_features @ features_fp32.transpose(0, 1)
        coefficients = torch.linalg.solve(gram, rhs).transpose(0, 1)
        reconstructed = coefficients @ basis_features
        errors = torch.linalg.vector_norm(
            features_fp32 - reconstructed, dim=-1
        )

    # Keep the unsorted order until after the basis blend, matching ApET.
    selected_indices = torch.topk(
        errors, k=num_keep_tokens, dim=0, largest=True
    ).indices

    working_features = features.clone()
    basis_slots = selected_indices[-basis_token_num:]
    working_features[basis_slots] = (
        0.5 * basis_features.to(features.dtype)
        + 0.5 * working_features[basis_slots]
    )
    working_features = _merge_dropped_tokens(
        working_features, selected_indices, basis_token_num
    )

    sorted_indices = selected_indices.sort().values
    return working_features[sorted_indices], sorted_indices


def qwen25vl_vision_tower_forward_apet(
    self, hidden_states: torch.Tensor, grid_thw: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Run the Qwen vision tower and apply ApET stage-1 compression."""

    hidden_states = self.patch_embed(hidden_states)
    rotary_pos_emb = self.rot_pos_emb(grid_thw)
    window_index, cu_window_seqlens = self.get_window_index(grid_thw)
    cu_window_seqlens = torch.tensor(
        cu_window_seqlens,
        device=hidden_states.device,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)

    seq_len, _ = hidden_states.size()
    hidden_states = hidden_states.reshape(
        seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
    )
    hidden_states = hidden_states[window_index, :, :]
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(
        seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1
    )
    rotary_pos_emb = rotary_pos_emb[window_index, :, :]
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    cu_seqlens = torch.repeat_interleave(
        grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]
    ).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    for layer_num, block in enumerate(self.blocks):
        if layer_num in self.fullatt_block_indexes:
            cu_seqlens_now = cu_seqlens
        else:
            cu_seqlens_now = cu_window_seqlens
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                block.__call__,
                hidden_states,
                cu_seqlens_now,
                None,
                position_embeddings,
            )
        else:
            hidden_states = block(
                hidden_states,
                cu_seqlens=cu_seqlens_now,
                position_embeddings=position_embeddings,
            )

    hidden_states = self.merger(hidden_states)
    reverse_indices = torch.argsort(window_index)
    hidden_states = hidden_states[reverse_indices, :]

    original_token_count = hidden_states.shape[0]
    stage1_ratio = float(getattr(self, "apet_stage1_ratio", 1.0))
    num_keep = max(1, int(original_token_count * stage1_ratio))
    basis_token_num = int(getattr(self, "apet_basis_token_num", 10))
    selected_features, selected_indices = apet_select_and_merge(
        hidden_states,
        num_keep_tokens=num_keep,
        basis_token_num=basis_token_num,
        ridge=1e-5,
    )

    self.last_selected_indices = selected_indices
    self.last_apet_original_tokens = original_token_count
    self.last_apet_stage1_tokens = selected_features.shape[0]
    return selected_features, selected_indices, original_token_count


def _prune_apet_layer(
    hidden_states: torch.Tensor,
    position_ids: torch.Tensor,
    causal_mask: Optional[torch.Tensor],
    text_image_mask: torch.Tensor,
    stage2_ratio: float,
    basis_token_num: int,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Apply ApET stage-2 compression while preserving text between images."""

    if hidden_states.shape[0] != 1:
        raise ValueError("ApET currently supports batch_size=1 only")

    image_positions = (~text_image_mask[0].bool()).nonzero(as_tuple=True)[0]
    if image_positions.numel() == 0:
        return hidden_states, position_ids, causal_mask, text_image_mask

    image_features = hidden_states[0].index_select(0, image_positions)
    num_keep = max(1, int(image_features.shape[0] * float(stage2_ratio)))
    selected_features, selected_local_indices = apet_select_and_merge(
        image_features,
        num_keep_tokens=num_keep,
        basis_token_num=basis_token_num,
        ridge=1e-1,
    )

    selected_positions = image_positions.index_select(0, selected_local_indices)
    keep_mask = text_image_mask[0].bool().clone()
    keep_mask[selected_positions] = True
    keep_indices = keep_mask.nonzero(as_tuple=True)[0]
    hidden_states = hidden_states.index_copy(1, selected_positions, selected_features.unsqueeze(0))
    hidden_states = hidden_states.index_select(1, keep_indices)
    position_ids = position_ids.index_select(-1, keep_indices)

    if causal_mask is not None:
        if causal_mask.ndim == 2:
            causal_mask = causal_mask.index_select(-1, keep_indices)
        elif causal_mask.ndim == 4:
            causal_mask = causal_mask.index_select(-2, keep_indices)
            causal_mask = causal_mask.index_select(-1, keep_indices)

    text_image_mask = text_image_mask.index_select(-1, keep_indices)
    return hidden_states, position_ids, causal_mask, text_image_mask


def qwen25vl_model_forward_apet(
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
    cache_position: Optional[torch.LongTensor] = None,
) -> Union[Tuple, BaseModelOutputWithPast]:
    """Qwen decoder forward with ApET stage-2 pruning after layer 14."""

    output_attentions = (
        output_attentions
        if output_attentions is not None
        else self.config.output_attentions
    )
    output_hidden_states = (
        output_hidden_states
        if output_hidden_states is not None
        else self.config.output_hidden_states
    )
    use_cache = use_cache if use_cache is not None else self.config.use_cache
    return_dict = (
        return_dict if return_dict is not None else self.config.use_return_dict
    )

    if (input_ids is None) == (inputs_embeds is None):
        raise ValueError("Specify exactly one of input_ids or inputs_embeds")

    if self.gradient_checkpointing and self.training and use_cache:
        use_cache = False

    if use_cache and past_key_values is None and not torch.jit.is_tracing():
        past_key_values = DynamicCache()

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if cache_position is None:
        past_seen_tokens = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        cache_position = torch.arange(
            past_seen_tokens,
            past_seen_tokens + inputs_embeds.shape[1],
            device=inputs_embeds.device,
        )

    if position_ids is None:
        position_ids = cache_position.view(1, 1, -1).expand(
            3, inputs_embeds.shape[0], -1
        )
    elif position_ids.dim() == 2:
        position_ids = position_ids[None, ...].expand(
            3, position_ids.shape[0], -1
        )

    causal_mask = self._update_causal_mask(
        attention_mask,
        inputs_embeds,
        cache_position,
        past_key_values,
        output_attentions,
    )
    hidden_states = inputs_embeds
    position_embeddings = self.rotary_emb(hidden_states, position_ids)

    all_hidden_states = () if output_hidden_states else None
    all_self_attns = () if output_attentions else None
    next_decoder_cache = None
    target_layer = int(getattr(self, "apet_target_layer", 14))
    stage2_ratio = float(getattr(self, "apet_stage2_ratio", 1.0 / 3.0))
    basis_token_num = int(getattr(self, "apet_basis_token_num", 10))
    text_image_mask = getattr(self, "text_image_mask", None)
    did_prune = False

    for layer_index, decoder_layer in enumerate(self.layers):
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if self.gradient_checkpointing and self.training:
            layer_outputs = self._gradient_checkpointing_func(
                decoder_layer.__call__,
                hidden_states,
                causal_mask,
                position_ids,
                past_key_values,
                output_attentions,
                use_cache,
                cache_position,
                position_embeddings,
            )
        else:
            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        hidden_states = layer_outputs[0]
        if use_cache:
            next_decoder_cache = layer_outputs[2 if output_attentions else 1]
        if output_attentions:
            all_self_attns += (layer_outputs[1],)

        rank_layer = layer_index + 1
        if (
            not did_prune
            and rank_layer == target_layer
            and hidden_states.shape[1] > 1
            and text_image_mask is not None
            and stage2_ratio < 1.0
        ):
            hidden_states, position_ids, causal_mask, text_image_mask = (
                _prune_apet_layer(
                    hidden_states,
                    position_ids,
                    causal_mask,
                    text_image_mask,
                    stage2_ratio,
                    basis_token_num,
                )
            )
            position_embeddings = self.rotary_emb(
                hidden_states, position_ids
            )
            self.text_image_mask = text_image_mask
            self.last_apet_stage2_tokens = int(
                (~text_image_mask[0].bool()).sum().item()
            )
            did_prune = True

    hidden_states = self.norm(hidden_states)
    if output_hidden_states:
        all_hidden_states += (hidden_states,)

    next_cache = next_decoder_cache if use_cache else None
    if not return_dict:
        return tuple(
            value
            for value in (
                hidden_states,
                next_cache,
                all_hidden_states,
                all_self_attns,
            )
            if value is not None
        )

    return BaseModelOutputWithPast(
        last_hidden_state=hidden_states,
        past_key_values=next_cache,
        hidden_states=all_hidden_states,
        attentions=all_self_attns,
    )
