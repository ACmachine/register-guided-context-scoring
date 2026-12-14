# Includes code adapted from PruneSiD (Apache-2.0), see THIRD_PARTY_NOTICES.md.
# Includes code adapted from Hugging Face Transformers Qwen2.5-VL (Apache-2.0).
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
"""
PruneSiD: Prune Redundancy, Preserve Essence (ICLR 2026)
Adapted for Qwen2.5-VL from https://github.com/ZhengyaoFang/PruneSID

Core algorithm: PCA semantic grouping + intra-group NMS.
"""
import math
from typing import Optional, List, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from transformers.utils import is_flash_attn_2_available, logging
from qwen25vl.configuration_qwen2_5_vl import Qwen2_5_VLConfig, Qwen2_5_VLVisionConfig

if is_flash_attn_2_available():
    from flash_attn import flash_attn_varlen_func
    from flash_attn.layers.rotary import apply_rotary_emb
else:
    flash_attn_varlen_func = None
    apply_rotary_emb = None

logger = logging.get_logger(__name__)


# --------------- PruneSiD core algorithm ---------------

def pca_group(features, min_components=32):
    """PCA-based semantic grouping: assign each token to its dominant principal component."""
    with torch.amp.autocast('cuda', enabled=False):
        standard_features = torch.sigmoid(features.float()).permute(1, 0)
        components = min(min_components, *standard_features.shape)
        _, _, V = torch.pca_lowrank(standard_features, q=components)
    V = torch.abs(V)
    belong_components = torch.argmax(V, dim=1)
    return V, belong_components


def nms(similarity_matrix, scores, threshold):
    """Non-maximum suppression within a semantic group."""
    keep = []
    while scores.sum() > 0:
        max_idx = scores.argmax(axis=0)
        scores[max_idx] = 0
        keep.append(max_idx)
        condition = similarity_matrix[max_idx] > threshold
        scores[condition] = 0
    return keep


def prunesid_select(hidden_states, need_token_num):
    """
    PruneSiD token selection: PCA grouping → intra-group NMS → balanced allocation.
    Returns selected indices tensor.
    """
    N = hidden_states.shape[0]
    if N <= 16 or need_token_num >= N:
        return None

    need_token_num = max(need_token_num, 16)

    projector_lengths, belong_components = pca_group(
        hidden_states, min_components=max(int(need_token_num / 4), 4)
    )
    projector_scores = projector_lengths.clone()

    projector_mask = belong_components.unsqueeze(1).repeat(1, projector_lengths.shape[1])
    index_map = torch.arange(projector_lengths.shape[1], device=projector_lengths.device).unsqueeze(0).repeat(projector_lengths.shape[0], 1)
    weights_mask = torch.where(projector_mask != index_map)
    projector_lengths[weights_mask] = 0
    projector_scores[weights_mask] = 0

    normalized_states = F.normalize(hidden_states, p=2, dim=-1)
    group_similarity = torch.bmm(
        normalized_states.unsqueeze(0), normalized_states.T.unsqueeze(0)
    )[0]
    sim_mean = group_similarity.triu(diagonal=0).mean()
    group_similarity = group_similarity.to(torch.float32).cpu().numpy()

    ratio = max(need_token_num / (N / 18), 1)
    given_scores = torch.arange(
        projector_lengths.shape[0], 0, -1,
        device=projector_lengths.device, dtype=projector_lengths.dtype
    )

    group_idxs = []
    for g in range(projector_lengths.shape[1]):
        group_indices = torch.where(belong_components == g)[0].cpu().numpy()
        if group_indices.shape[0] == 0:
            group_idxs.append(np.array([]))
            continue
        g_similarity = group_similarity[group_indices, :][:, group_indices]
        g_scores = projector_lengths[:, g][group_indices].cpu().numpy()
        keep_indices = nms(g_similarity, g_scores, float(ratio * sim_mean))
        keep_indices = group_indices[keep_indices]
        projector_scores[keep_indices, g] = given_scores[:keep_indices.shape[0]]
        group_idxs.append(keep_indices)

    keep_nms_counts = torch.tensor(
        [group_idxs[i].shape[0] for i in range(len(group_idxs))],
        device=projector_lengths.device
    )
    group_counts = (projector_mask == index_map).sum(dim=0)

    group_lower_bound = torch.ones(group_counts.shape[0], device=group_counts.device)
    group_lower_bound = torch.min(
        torch.cat([group_lower_bound.unsqueeze(0), group_counts.unsqueeze(0)], dim=0), dim=0
    )[0]

    group_upper_bound = torch.ones(group_counts.shape[0], device=group_counts.device) * 5 * math.ceil(need_token_num / 64)
    group_upper_bound = torch.min(
        torch.cat([group_upper_bound.unsqueeze(0), group_counts.unsqueeze(0)], dim=0), dim=0
    )[0]
    group_upper_bound = torch.min(
        torch.cat([group_upper_bound.unsqueeze(0), keep_nms_counts.unsqueeze(0)], dim=0), dim=0
    )[0]
    while group_upper_bound.sum() < need_token_num:
        group_upper_bound = group_upper_bound + 1
        group_upper_bound = torch.min(
            torch.cat([group_upper_bound.unsqueeze(0), group_counts.unsqueeze(0)], dim=0), dim=0
        )[0]

    other_token_nums = max(0, need_token_num - group_lower_bound.sum())
    norm_group_counts = keep_nms_counts / keep_nms_counts.sum()
    cumulative_sum = torch.cumsum(norm_group_counts, dim=0)
    other_token_d = (cumulative_sum * other_token_nums).round().int()
    other_token_d = other_token_d - torch.cat([torch.zeros(1, device=other_token_d.device), other_token_d[:-1]])
    group_token_d = other_token_d + group_lower_bound

    group_token_d = torch.min(
        torch.cat([group_token_d.unsqueeze(0), group_upper_bound.unsqueeze(0)], dim=0), dim=0
    )[0]
    group_mean_sort_index = torch.argsort(keep_nms_counts, descending=True, dim=0)
    filling_group = 0

    while group_token_d.sum() < other_token_nums + group_lower_bound.sum():
        filling_num = min(
            group_upper_bound[group_mean_sort_index[filling_group]] - group_token_d[group_mean_sort_index[filling_group]],
            other_token_nums + group_lower_bound.sum() - group_token_d.sum()
        )
        group_token_d[group_mean_sort_index[filling_group]] += filling_num
        filling_group += 1

    projector_sort_index = torch.argsort(projector_scores, descending=True, dim=0)
    important_indices = []
    for g in range(len(group_token_d)):
        important_indices.append(projector_sort_index[:, g][:int(group_token_d[g])])
    important_indices = torch.cat(important_indices, dim=0)[:need_token_num]

    if important_indices.shape[0] > 150:
        important_indices = important_indices.sort()[0]
    return important_indices


# --------------- Qwen2.5-VL ViT forward with PruneSiD ---------------

def qwen25vl_vision_tower_forward_prunesid(self, hidden_states: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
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
    hidden_states = hidden_states.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
    hidden_states = hidden_states[window_index, :, :]
    hidden_states = hidden_states.reshape(seq_len, -1)
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len // self.spatial_merge_unit, self.spatial_merge_unit, -1)
    rotary_pos_emb = rotary_pos_emb[window_index, :, :]
    rotary_pos_emb = rotary_pos_emb.reshape(seq_len, -1)
    emb = torch.cat((rotary_pos_emb, rotary_pos_emb), dim=-1)
    position_embeddings = (emb.cos(), emb.sin())

    cu_seqlens = torch.repeat_interleave(grid_thw[:, 1] * grid_thw[:, 2], grid_thw[:, 0]).cumsum(
        dim=0,
        dtype=grid_thw.dtype if torch.jit.is_tracing() else torch.int32,
    )
    cu_seqlens = F.pad(cu_seqlens, (1, 0), value=0)

    for layer_num, blk in enumerate(self.blocks):
        if layer_num in self.fullatt_block_indexes:
            cu_seqlens_now = cu_seqlens
        else:
            cu_seqlens_now = cu_window_seqlens
        if self.gradient_checkpointing and self.training:
            hidden_states = self._gradient_checkpointing_func(
                blk.__call__, hidden_states, cu_seqlens_now, None, position_embeddings
            )
        else:
            hidden_states = blk(hidden_states, cu_seqlens=cu_seqlens_now, position_embeddings=position_embeddings)

    hidden_states = self.merger(hidden_states)
    reverse_indices = torch.argsort(window_index)
    hidden_states = hidden_states[reverse_indices, :]

    ###### PruneSiD ######
    image_feature_length = hidden_states.shape[0]
    need_token_num = max(round(image_feature_length * self.budgets), 16)
    selected_indices = prunesid_select(hidden_states, need_token_num)

    if selected_indices is None:
        return hidden_states, torch.arange(image_feature_length, device=hidden_states.device), image_feature_length

    selected_indices = selected_indices.to(hidden_states.device)
    hidden_states_save = hidden_states[selected_indices, :]
    ###### PruneSiD ######

    return hidden_states_save, selected_indices, image_feature_length
