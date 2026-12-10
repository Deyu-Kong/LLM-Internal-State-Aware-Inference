"""Unit tests for Exp-2 Qwen3.5-9B + MTP Dynamic Draft-Length Controller."""
from __future__ import annotations

import math
import numpy as np
import torch

from state_inference.speculative.vllm_mtp_controller import (
    DynamicMTPControllerPlugin,
    LinearSpecModel,
    compute_logits_confidence,
    geometric_expected_tokens,
    select_optimal_k,
)


def test_compute_logits_confidence_monotonic():
    # Row 0: peaked logits (high confidence, low entropy); Row 1: flat uniform logits
    logits = torch.zeros((2, 100), dtype=torch.float32)
    logits[0, 7] = 12.0
    logits[0, 3] = 2.0
    top1, margin, ent = compute_logits_confidence(logits)
    assert float(top1[0]) > 0.99
    assert float(margin[0]) > 0.99
    assert float(ent[0]) < 0.05
    assert float(top1[1]) < 0.02
    assert float(margin[1]) < 1e-6
    assert float(ent[1]) > 0.40


def test_select_optimal_k_adapts_to_accept_prob_and_cost():
    costs = {0: 1.0, 1: 1.15, 2: 1.30, 3: 1.46, 4: 1.63, 5: 1.81}
    cands = [0, 1, 2, 3, 4, 5]
    # Very low acceptance -> skip speculation (k=0)!
    assert select_optimal_k(0.05, costs, cands) == 0
    # Medium acceptance -> moderate k
    k_mid = select_optimal_k(0.55, costs, cands)
    assert 1 <= k_mid <= 3
    # High acceptance -> aggressive k=5
    assert select_optimal_k(0.95, costs, cands) == 5
    # Verify geometric expected tokens identity
    assert math.isclose(geometric_expected_tokens(0, 0.8), 1.0)
    assert math.isclose(geometric_expected_tokens(3, 0.5), 1.0 + 0.5 + 0.25 + 0.125, rel_tol=1e-4)


def test_negative_condition_auto_fallback_trips_to_zero():
    plugin = DynamicMTPControllerPlugin(
        mode="history_only",
        k_max=5,
        enable_negative_fallback=True,
        fallback_window=4,
        fallback_min_accept_rate=0.30,
    )
    for _ in range(4):
        plugin._recent_accept_rates.append(0.10)
    feats = [{"ema_accept_rate": 0.85, "target_top1_prob": 0.9, "h_step_drift": 0.1}]
    caps = plugin._decide_pre_draft_caps(feats)
    assert caps == [0]
    assert plugin.stats.fallback_bypass_rounds == 1


def test_linear_spec_model_roundtrip():
    m = LinearSpecModel(
        feature_names=["a", "b"],
        mean=np.array([0.5, 0.2]),
        scale=np.array([0.25, 0.1]),
        coef=np.array([1.0, -0.5]),
        intercept=0.0,
    )
    p_hi = m.predict_prob({"a": 1.0, "b": 0.0})
    p_lo = m.predict_prob({"a": 0.0, "b": 0.5})
    assert 0.9 < p_hi < 1.0
    assert 0.0 < p_lo < 0.1
