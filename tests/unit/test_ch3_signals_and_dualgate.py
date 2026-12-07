"""Unit tests for Chapter 3 internal-state signals, checkpoint triggers, and dual-gate logic."""
import math
import pytest

from state_inference.signals import (
    SpeculativeHistoryTracker,
    cosine_representation_drift,
    max_history_cache_similarity,
    normalized_attention_entropy,
    relative_kv_norms,
)
from state_inference.thinking import (
    DualGateConfig,
    DualGateThinkingController,
    build_checkpoint_trigger,
)


def test_normalized_attention_entropy_bounds():
    peaked = normalized_attention_entropy([[1.0, 0.0, 0.0, 0.0]])
    uniform = normalized_attention_entropy([[0.25, 0.25, 0.25, 0.25]])
    assert peaked["mean"] < 1e-6
    assert math.isclose(uniform["mean"], 1.0, rel_tol=1e-5)


def test_relative_kv_norms_and_drift():
    norms = relative_kv_norms([[3.0, 4.0]], [[0.0, 2.0]], history_k_means=[2.5], history_v_means=[2.0])
    assert math.isclose(norms["k_norm_mean"], 5.0, rel_tol=1e-6)
    assert math.isclose(norms["k_norm_rel"], 2.0, rel_tol=1e-6)
    assert math.isclose(norms["v_norm_rel"], 1.0, rel_tol=1e-6)

    assert math.isclose(cosine_representation_drift([1.0, 0.0], [1.0, 0.0]), 0.0, abs_tol=1e-7)
    assert math.isclose(cosine_representation_drift([1.0, 0.0], [0.0, 1.0]), 1.0, abs_tol=1e-7)


def test_max_history_cache_similarity_respects_local_exclusion():
    hist = [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]
    # Exclude the most recent entry (index 2); index 0 still matches [1, 0].
    assert math.isclose(max_history_cache_similarity([1.0, 0.0], hist, exclude_recent=1), 1.0, abs_tol=1e-6)
    # With only 1 entry and exclude_recent=1, no eligible history exists.
    assert max_history_cache_similarity([1.0, 0.0], [[1.0, 0.0]], exclude_recent=1) == 0.0


def test_speculative_history_tracker():
    tracker = SpeculativeHistoryTracker(window_size=2)
    assert tracker.features()["rounds_observed"] == 0.0
    tracker.record(draft_length=4, accepted_tokens=4, draft_entropy=0.2)
    tracker.record(draft_length=4, accepted_tokens=2, draft_entropy=0.8)
    feats = tracker.features()
    assert feats["last_accepted"] == 2.0
    assert math.isclose(feats["mean_accept_rate"], 0.75, rel_tol=1e-6)
    assert math.isclose(feats["accepted_variance"], 1.0, rel_tol=1e-6)
    assert math.isclose(feats["last_draft_entropy"], 0.8, rel_tol=1e-6)


def test_three_checkpoint_triggers():
    fixed = build_checkpoint_trigger("fixed_stride", stride=32)
    assert not fixed.should_trigger(16, "step")
    assert fixed.should_trigger(32, "step")
    assert not fixed.should_trigger(48, "step")
    assert fixed.should_trigger(64, "step")

    para = build_checkpoint_trigger("paragraph_boundary", min_tokens=10)
    assert not para.should_trigger(5, "\n\n")
    assert para.should_trigger(12, "done.\n\n")
    assert not para.should_trigger(15, "\n\n")

    anchor = build_checkpoint_trigger("reflection_anchor", min_tokens=10)
    assert not anchor.should_trigger(12, "compute 3+4=7")
    assert anchor.should_trigger(12, "Wait, let me double check")


def test_dual_gate_intercept_then_safe_stop_and_answer_protection():
    cfg = DualGateConfig(
        min_thinking_tokens=10,
        max_thinking_tokens=100,
        confirm_window=2,
        redundancy_threshold=0.7,
        confidence_threshold=0.65,
        mode="dual_gate",
    )
    ctrl = DualGateThinkingController(cfg)
    probe_calls = []

    for _ in range(10):
        ctrl.observe_token("x")

    # First high-redundancy hit: window not full -> Gate 2 must NOT be called.
    d1 = ctrl.evaluate_step(True, redundancy_fn=lambda: 0.8, probe_confidence_fn=lambda: probe_calls.append(1) or 0.9)
    assert d1.action == "continue"
    assert not d1.gate2_called
    assert len(probe_calls) == 0

    # Second consecutive hit -> Gate 1 triggers, Gate 2 returns low confidence -> intercept risk!
    d2 = ctrl.evaluate_step(True, redundancy_fn=lambda: 0.85, probe_confidence_fn=lambda: probe_calls.append(2) or 0.3)
    assert d2.action == "intercept_risk"
    assert d2.gate1_triggered and d2.gate2_called and d2.gate2_passed is False
    assert ctrl.in_think is True
    assert ctrl.stats.risk_interceptions == 1

    # After interception, consecutive_hits reset -> need 2 more hits before Gate 2 runs again.
    d3 = ctrl.evaluate_step(True, redundancy_fn=lambda: 0.9, probe_confidence_fn=lambda: probe_calls.append(3) or 0.9)
    assert d3.action == "continue"
    assert not d3.gate2_called

    d4 = ctrl.evaluate_step(True, redundancy_fn=lambda: 0.92, probe_confidence_fn=lambda: probe_calls.append(4) or 0.85)
    assert d4.action == "early_stop"
    assert d4.inject_text == "</think>"
    assert ctrl.in_think is False
    assert ctrl.stats.gate2_calls == 2

    # Outside thinking segment: zero intervention even if checkpoint=True.
    d5 = ctrl.evaluate_step(True, redundancy_fn=lambda: 1.0, probe_confidence_fn=lambda: 1.0)
    assert d5.action == "continue"
    assert not d5.gate2_called


def test_dual_gate_ablation_modes():
    c1 = DualGateThinkingController(DualGateConfig(min_thinking_tokens=0, confirm_window=1, mode="channel1_only"))
    res = c1.evaluate_step(True, redundancy_fn=lambda: 0.9)
    assert res.action == "early_stop" and not res.gate2_called

    sb = DualGateThinkingController(DualGateConfig(min_thinking_tokens=0, max_thinking_tokens=5, mode="static_budget"))
    for _ in range(5):
        sb.observe_token("t")
    assert sb.evaluate_step(False).action == "budget_stop"

    fc = DualGateThinkingController(DualGateConfig(min_thinking_tokens=0, max_thinking_tokens=5, mode="full_cot"))
    for _ in range(10):
        fc.observe_token("t")
    assert fc.evaluate_step(True, redundancy_fn=lambda: 1.0, probe_confidence_fn=lambda: 1.0).action == "continue"
