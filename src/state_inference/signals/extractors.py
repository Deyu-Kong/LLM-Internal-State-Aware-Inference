"""Read-only statistical feature extractors for Chapter 3 internal-state signals.

Implements the four core base signals plus optional speculative decoding history
statistics defined in Section 3.2.1 without mutating caller tensors or caches.
Works with Python sequences (lightweight CPU tests) and PyTorch tensors.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence


def _to_float_list(vec) -> list[float]:
    if hasattr(vec, "detach"):
        return [float(x) for x in vec.detach().reshape(-1).tolist()]
    return [float(x) for x in vec]


def _l2_norm(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values))


def _cosine_similarity(a: Sequence[float], b: Sequence[float], eps: float = 1e-9) -> float:
    va = _to_float_list(a)
    vb = _to_float_list(b)
    if len(va) != len(vb) or not va:
        raise ValueError("Vectors must be nonempty and have identical dimensions")
    dot = sum(x * y for x, y in zip(va, vb))
    denom = _l2_norm(va) * _l2_norm(vb) + eps
    return max(-1.0, min(1.0, dot / denom))


def normalized_attention_entropy(attn_weights, eps: float = 1e-9) -> dict[str, float]:
    """Compute length-normalized per-head attention entropy and layer summary.

    Accepts a 1D distribution (single head, length t) or 2D array [H, t].
    """
    if hasattr(attn_weights, "detach"):
        rows = attn_weights.detach().tolist()
    else:
        rows = attn_weights
    if not rows:
        raise ValueError("Attention weights must be nonempty")
    if isinstance(rows[0], (int, float)):
        rows = [rows]
    entropies = []
    for head in rows:
        t = len(head)
        if t == 0:
            raise ValueError("Attention head distribution must be nonempty")
        raw = -sum(float(p) * math.log(max(float(p), 0.0) + eps) for p in head)
        norm = raw / math.log(max(t, 2))
        entropies.append(max(0.0, norm))
    entropies_sorted = sorted(entropies)
    n = len(entropies_sorted)
    p90_idx = min(n - 1, int(0.9 * (n - 1)))
    return {
        "mean": sum(entropies) / n,
        "min": entropies_sorted[0],
        "p90": entropies_sorted[p90_idx],
        "max": entropies_sorted[-1],
    }


def relative_kv_norms(
    k_heads,
    v_heads,
    history_k_means: Sequence[float] = (),
    history_v_means: Sequence[float] = (),
    eps: float = 1e-9,
) -> dict[str, float]:
    """Compute current-step K/V L2 norms and relative ratios vs. recent window."""
    if hasattr(k_heads, "detach"):
        k_rows = k_heads.detach().tolist()
        v_rows = v_heads.detach().tolist()
    else:
        k_rows, v_rows = k_heads, v_heads
    if not k_rows or not v_rows:
        raise ValueError("Key and value vectors must be nonempty")
    if isinstance(k_rows[0], (int, float)):
        k_rows = [k_rows]
    if isinstance(v_rows[0], (int, float)):
        v_rows = [v_rows]
    k_mean = sum(_l2_norm([float(x) for x in h]) for h in k_rows) / len(k_rows)
    v_mean = sum(_l2_norm([float(x) for x in h]) for h in v_rows) / len(v_rows)
    k_ref = (sum(history_k_means) / len(history_k_means)) if history_k_means else k_mean
    v_ref = (sum(history_v_means) / len(history_v_means)) if history_v_means else v_mean
    return {
        "k_norm_mean": k_mean,
        "v_norm_mean": v_mean,
        "k_norm_rel": k_mean / (k_ref + eps),
        "v_norm_rel": v_mean / (v_ref + eps),
    }


def cosine_representation_drift(curr_vec, prev_vec, eps: float = 1e-9) -> float:
    """Cosine distance 1 - cos(curr, prev) for depth-level or step-level drift."""
    return 1.0 - _cosine_similarity(curr_vec, prev_vec, eps=eps)


def max_history_cache_similarity(
    curr_summary,
    history_summaries: Sequence,
    exclude_recent: int = 1,
    eps: float = 1e-9,
) -> float:
    """Maximum cosine similarity against historical block/step summaries.

    Excludes the most recent `exclude_recent` summaries (local exclusion radius
    delta_loc) to focus on medium/long-range semantic repetition and spinning.
    Returns 0.0 when no eligible historical summary exists yet.
    """
    if exclude_recent < 0:
        raise ValueError("exclude_recent must be non-negative")
    eligible_count = len(history_summaries) - exclude_recent
    if eligible_count <= 0:
        return 0.0
    return max(
        _cosine_similarity(curr_summary, history_summaries[i], eps=eps)
        for i in range(eligible_count)
    )


@dataclass
class SpeculativeRoundRecord:
    draft_length: int
    accepted_tokens: int
    draft_entropy: float


class SpeculativeHistoryTracker:
    """Sliding-window tracker for optional speculative decoding path signals.

    Strictly records completed target-verification rounds only (no future leak).
    """

    def __init__(self, window_size: int = 8):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.window_size = window_size
        self._history: deque[SpeculativeRoundRecord] = deque(maxlen=window_size)

    def record(self, draft_length: int, accepted_tokens: int, draft_entropy: float) -> None:
        if draft_length < 0 or accepted_tokens < 0 or accepted_tokens > draft_length + 1:
            raise ValueError("Invalid draft_length or accepted_tokens")
        if not math.isfinite(draft_entropy) or draft_entropy < 0.0:
            raise ValueError("draft_entropy must be finite and non-negative")
        self._history.append(
            SpeculativeRoundRecord(
                draft_length=draft_length,
                accepted_tokens=accepted_tokens,
                draft_entropy=draft_entropy,
            )
        )

    def features(self) -> dict[str, float]:
        if not self._history:
            return {
                "last_accepted": 0.0,
                "mean_accept_rate": 0.0,
                "accepted_variance": 0.0,
                "last_draft_entropy": 0.0,
                "rounds_observed": 0.0,
            }
        last = self._history[-1]
        rates = [
            (r.accepted_tokens / r.draft_length) if r.draft_length > 0 else 1.0
            for r in self._history
        ]
        acc = [float(r.accepted_tokens) for r in self._history]
        mean_acc = sum(acc) / len(acc)
        var_acc = sum((x - mean_acc) ** 2 for x in acc) / len(acc)
        return {
            "last_accepted": float(last.accepted_tokens),
            "mean_accept_rate": sum(rates) / len(rates),
            "accepted_variance": var_acc,
            "last_draft_entropy": float(last.draft_entropy),
            "rounds_observed": float(len(self._history)),
        }
