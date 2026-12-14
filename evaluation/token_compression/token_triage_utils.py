"""
Token Triage Utilities: Merge and Summary operations for visual tokens.

Used in the Idea A verification experiment to test whether replacing
Top-K with keep+merge+summarize improves performance.

All operations are inference-only (no training required).
"""

import torch
import torch.nn.functional as F


def bipartite_merge(tokens, scores, n_output, position_indices=None):
    """Merge tokens by iteratively combining the most similar pair.

    A simplified version of ToME (Bolya et al., ICLR 2023) bipartite matching.
    Greedily merges the two most similar tokens until ``n_output`` remain.

    Args:
        tokens: [N, D] tensor of token features.
        scores: [N] importance scores (used for weighted averaging).
        n_output: Number of output merged tokens.
        position_indices: [N] original position indices.  If provided, each
            merged token inherits the position of its higher-scoring source.

    Returns:
        merged_tokens: [n_output, D] merged features.
        merged_positions: [n_output] position indices (or None).
    """
    N, D = tokens.shape
    if N <= n_output:
        pos = position_indices if position_indices is not None else None
        return tokens, pos

    current_tokens = tokens.clone()
    current_scores = scores.clone()
    current_positions = position_indices.clone() if position_indices is not None else None
    current_weights = torch.ones(N, device=tokens.device, dtype=tokens.dtype)

    while current_tokens.shape[0] > n_output:
        n = current_tokens.shape[0]
        sim = F.cosine_similarity(
            current_tokens.unsqueeze(1), current_tokens.unsqueeze(0), dim=-1
        )
        sim.fill_diagonal_(-1.0)
        flat_idx = sim.argmax()
        i, j = flat_idx // n, flat_idx % n

        wi, wj = current_weights[i], current_weights[j]
        total_w = wi + wj
        new_token = (current_tokens[i] * wi + current_tokens[j] * wj) / total_w
        new_score = max(current_scores[i].item(), current_scores[j].item())
        new_weight = total_w

        if current_positions is not None:
            new_pos = current_positions[i] if current_scores[i] >= current_scores[j] else current_positions[j]

        keep_mask = torch.ones(n, dtype=torch.bool, device=tokens.device)
        keep_mask[i] = False
        keep_mask[j] = False
        current_tokens = torch.cat([current_tokens[keep_mask], new_token.unsqueeze(0)], dim=0)
        current_scores = torch.cat([
            current_scores[keep_mask],
            torch.tensor([new_score], device=tokens.device, dtype=current_scores.dtype),
        ])
        current_weights = torch.cat([
            current_weights[keep_mask],
            torch.tensor([new_weight], device=tokens.device, dtype=current_weights.dtype),
        ])
        if current_positions is not None:
            current_positions = torch.cat([
                current_positions[keep_mask],
                new_pos.unsqueeze(0),
            ])

    merged_positions = current_positions if current_positions is not None else None
    return current_tokens, merged_positions


def fast_bipartite_merge(tokens, scores, n_output, position_indices=None):
    """Fast approximate merge using one round of bipartite matching.

    Splits tokens into two halves, matches each token in the smaller half
    to its most similar partner in the larger half, then merges the matched
    pairs.  Much faster than the iterative version for large N.

    Args:
        tokens: [N, D] token features.
        scores: [N] importance scores.
        n_output: Desired number of output tokens.
        position_indices: [N] original position indices.

    Returns:
        merged_tokens: [n_output, D].
        merged_positions: [n_output] or None.
    """
    N, D = tokens.shape
    if N <= n_output:
        return tokens, position_indices

    n_merge = N - n_output

    sorted_idx = scores.argsort(descending=True)
    tokens_sorted = tokens[sorted_idx]
    positions_sorted = position_indices[sorted_idx] if position_indices is not None else None

    dst = tokens_sorted[:n_output]
    src = tokens_sorted[n_output:]
    dst_pos = positions_sorted[:n_output] if positions_sorted is not None else None

    sim = F.cosine_similarity(src.unsqueeze(1), dst.unsqueeze(0), dim=-1)  # [n_merge, n_output]
    match_idx = sim.argmax(dim=1)  # [n_merge]

    counts = torch.ones(n_output, device=tokens.device, dtype=tokens.dtype)
    merged = dst.clone()
    for s_i in range(n_merge):
        d_i = match_idx[s_i].item()
        w = counts[d_i]
        merged[d_i] = (merged[d_i] * w + src[s_i]) / (w + 1)
        counts[d_i] += 1

    return merged, dst_pos


def attention_pool(tokens, n_summary=2):
    """Pool tokens into a small number of summary tokens via k-means.

    Uses a simple k-means clustering (training-free) to group tokens,
    then averages each cluster into one summary token.

    Args:
        tokens: [N, D] token features.
        n_summary: Number of summary tokens to produce.

    Returns:
        summary_tokens: [n_summary, D].
    """
    N, D = tokens.shape
    if N <= n_summary:
        if N < n_summary:
            pad = tokens.mean(dim=0, keepdim=True).expand(n_summary - N, -1)
            return torch.cat([tokens, pad], dim=0)
        return tokens

    indices = torch.linspace(0, N - 1, n_summary, device=tokens.device).long()
    centers = tokens[indices].clone()

    for _ in range(10):
        dists = torch.cdist(tokens.float(), centers.float())
        assignments = dists.argmin(dim=1)
        new_centers = torch.zeros_like(centers)
        for c in range(n_summary):
            mask = assignments == c
            if mask.any():
                new_centers[c] = tokens[mask].mean(dim=0)
            else:
                new_centers[c] = centers[c]
        if torch.allclose(new_centers, centers, atol=1e-6):
            break
        centers = new_centers

    return centers


def triage_select(hidden_states, scores, total_budget, strategy="topk",
                  keep_ratio=0.5, n_summary=2):
    """Apply a token selection strategy and return selected tokens + indices.

    Args:
        hidden_states: [N, D] all visual tokens after merger.
        scores: [N] importance scores from the scorer.
        total_budget: Number of final tokens to produce (K).
        strategy: One of "topk", "keep_merge", "keep_summary",
            "keep_merge_summary".
        keep_ratio: Fraction of budget allocated to kept (non-merged) tokens.
        n_summary: Number of summary tokens (for strategies with summary).

    Returns:
        selected_tokens: [K, D] final token features.
        selected_indices: [K] indices into the original N tokens.
            For merged/summary tokens, this is the index of the
            representative source token (for position encoding).
    """
    N, D = hidden_states.shape
    K = min(total_budget, N)

    if strategy == "topk":
        topk_idx = scores.topk(K).indices.sort().values
        return hidden_states[topk_idx], topk_idx

    all_sorted = scores.argsort(descending=True)
    all_positions = torch.arange(N, device=hidden_states.device)

    if strategy == "keep_merge":
        n_keep = max(1, int(K * keep_ratio))
        n_merge = K - n_keep

        keep_idx = all_sorted[:n_keep].sort().values
        keep_tokens = hidden_states[keep_idx]

        remaining_idx = all_sorted[n_keep:]
        remaining_tokens = hidden_states[remaining_idx]
        remaining_scores = scores[remaining_idx]
        remaining_positions = remaining_idx

        merged_tokens, merged_positions = fast_bipartite_merge(
            remaining_tokens, remaining_scores, n_merge,
            position_indices=remaining_positions,
        )

        selected_tokens = torch.cat([keep_tokens, merged_tokens], dim=0)
        selected_indices = torch.cat([keep_idx, merged_positions], dim=0)
        return selected_tokens, selected_indices

    if strategy == "keep_summary":
        n_keep = K - n_summary
        n_keep = max(1, min(n_keep, N))
        actual_summary = K - n_keep

        keep_idx = all_sorted[:n_keep].sort().values
        keep_tokens = hidden_states[keep_idx]

        dropped_idx = all_sorted[n_keep:]
        dropped_tokens = hidden_states[dropped_idx]

        summary_tokens = attention_pool(dropped_tokens, n_summary=actual_summary)

        mid_positions = dropped_idx[
            torch.linspace(0, len(dropped_idx) - 1, actual_summary, device=hidden_states.device).long()
        ]

        selected_tokens = torch.cat([keep_tokens, summary_tokens], dim=0)
        selected_indices = torch.cat([keep_idx, mid_positions], dim=0)
        return selected_tokens, selected_indices

    if strategy == "keep_merge_summary":
        n_keep = max(1, int(K * keep_ratio))
        actual_summary = min(n_summary, K - n_keep)
        n_merge = K - n_keep - actual_summary

        keep_idx = all_sorted[:n_keep].sort().values
        keep_tokens = hidden_states[keep_idx]

        mid_idx = all_sorted[n_keep: n_keep + max(n_merge * 2, n_merge + 1)]
        mid_tokens = hidden_states[mid_idx]
        mid_scores = scores[mid_idx]
        merged_tokens, merged_positions = fast_bipartite_merge(
            mid_tokens, mid_scores, max(n_merge, 0),
            position_indices=mid_idx,
        )

        dropped_start = n_keep + len(mid_idx)
        dropped_idx = all_sorted[dropped_start:]
        if len(dropped_idx) > 0 and actual_summary > 0:
            dropped_tokens = hidden_states[dropped_idx]
            summary_tokens = attention_pool(dropped_tokens, n_summary=actual_summary)
            summary_positions = dropped_idx[
                torch.linspace(0, len(dropped_idx) - 1, actual_summary, device=hidden_states.device).long()
            ]
        else:
            summary_tokens = torch.zeros(0, D, device=hidden_states.device, dtype=hidden_states.dtype)
            summary_positions = torch.zeros(0, device=hidden_states.device, dtype=torch.long)

        parts_t = [keep_tokens]
        parts_i = [keep_idx]
        if merged_tokens is not None and merged_tokens.shape[0] > 0:
            parts_t.append(merged_tokens)
            parts_i.append(merged_positions)
        if summary_tokens.shape[0] > 0:
            parts_t.append(summary_tokens)
            parts_i.append(summary_positions)

        selected_tokens = torch.cat(parts_t, dim=0)[:K]
        selected_indices = torch.cat(parts_i, dim=0)[:K]
        return selected_tokens, selected_indices

    raise ValueError(f"Unknown strategy: {strategy}")
