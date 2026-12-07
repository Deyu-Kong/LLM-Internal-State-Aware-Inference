"""Low-intrusion internal state statistical signals (Chapter 3, Section 3.2.1)."""
from .extractors import (
    SpeculativeHistoryTracker,
    cosine_representation_drift,
    max_history_cache_similarity,
    normalized_attention_entropy,
    relative_kv_norms,
)

__all__ = [
    "SpeculativeHistoryTracker",
    "cosine_representation_drift",
    "max_history_cache_similarity",
    "normalized_attention_entropy",
    "relative_kv_norms",
]
