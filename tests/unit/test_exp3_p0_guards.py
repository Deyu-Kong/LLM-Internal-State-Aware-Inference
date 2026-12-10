"""Unit tests for M2.5 P0 fixes: CH3-P0-01 (causal token triggers) and CH3-P0-02 (fail-closed Ch2)."""
from __future__ import annotations

import math

from state_inference.thinking.checkpoints import compute_causal_checkpoint_mask_from_token_ids
from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController


class _ByteTokenizer:
    """Minimal deterministic UTF-8 byte-level tokenizer covering multi-byte, LaTeX, and newlines."""

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(ids).decode("utf-8", errors="ignore")


def test_p0_01_prefix_invariance_no_future_leakage():
    """Identical prefix + completely different future suffix MUST yield identical triggers."""
    tok = _ByteTokenizer()
    prefix = (
        "Let's solve $\\frac{x^2 + 1}{2} = 5$.\n\n"
        "Wait, let me double-check the algebra with 中文多字节测试!\n"
        "Next step: x^2 = 9, so x = 3.\n\n"
        "Alternatively we verify x = 3."
    )
    prefix_ids = tok.encode(prefix)
    ckpts = [32, 64, 96, 128, len(prefix_ids)]

    suffix_short = " Done."
    suffix_long = ("\n\nWait, let me double-check again! " * 200) + "Final answer is 3."

    ids_a = prefix_ids + tok.encode(suffix_short)
    ids_b = prefix_ids + tok.encode(suffix_long)

    for kind in ("fixed_stride_128", "fixed_stride_256", "paragraph_boundary", "reflection_anchor"):
        mask_a = compute_causal_checkpoint_mask_from_token_ids(ids_a, ckpts, tok.decode, kind)
        mask_b = compute_causal_checkpoint_mask_from_token_ids(ids_b, ckpts, tok.decode, kind)
        assert mask_a == mask_b, f"Future leakage detected for {kind}: {mask_a} != {mask_b}"


def test_p0_01_multibyte_cross_token_newline_and_short_trace():
    tok = _ByteTokenizer()
    # Split newline across two checkpoints & include Chinese multi-byte UTF-8 boundary
    text = "第一步推导结果是：\\boxed{42}\n\nWait, verify."
    ids = tok.encode(text)
    # Place a checkpoint in the middle of a 3-byte UTF-8 character and right after \n\n
    ckpts = [5, 25, len(ids)]
    mask_para = compute_causal_checkpoint_mask_from_token_ids(ids, ckpts, tok.decode, "paragraph_boundary", min_tokens=4)
    mask_refl = compute_causal_checkpoint_mask_from_token_ids(ids, ckpts, tok.decode, "reflection_anchor", min_tokens=4)
    assert mask_para[-1] is True
    assert mask_refl[-1] is True
    # Short trace with 0 checkpoints
    assert compute_causal_checkpoint_mask_from_token_ids([], [], tok.decode, "paragraph_boundary") == []


def test_p0_02_dual_gate_fail_closed_on_missing_nan_inf_and_error():
    cfg = DualGateConfig(
        min_thinking_tokens=64,
        max_thinking_tokens=1024,
        confirm_window=1,
        redundancy_threshold=0.70,
        confidence_threshold=0.70,
        mode="dual_gate",
    )

    # 1. Missing (None) probe confidence MUST fail closed, never early_stop
    ctrl = DualGateThinkingController(cfg)
    ctrl.thinking_tokens = 128
    dec = ctrl.evaluate_step(True, redundancy_fn=lambda: 0.99, probe_confidence_fn=lambda: None)
    assert dec.action == "fail_closed"
    assert dec.gate2_passed is False
    assert ctrl.in_think is True
    assert ctrl.stats.fail_closed_count == 1

    # 2. NaN / Inf probe confidence MUST fail closed
    for bad in (float("nan"), float("inf"), float("-inf")):
        ctrl2 = DualGateThinkingController(cfg)
        ctrl2.thinking_tokens = 128
        dec2 = ctrl2.evaluate_step(True, redundancy_fn=lambda: 0.99, probe_confidence_fn=lambda b=bad: b)
        assert dec2.action == "fail_closed"
        assert ctrl2.in_think is True
        assert ctrl2.stats.fail_closed_count == 1

    # 3. Exception / timeout inside probe_confidence_fn MUST fail closed
    def _boom():
        raise TimeoutError("probe timed out")

    ctrl3 = DualGateThinkingController(cfg)
    ctrl3.thinking_tokens = 128
    dec3 = ctrl3.evaluate_step(True, redundancy_fn=lambda: 0.99, probe_confidence_fn=_boom)
    assert dec3.action == "fail_closed"
    assert dec3.fail_closed_reason == "probe_error:TimeoutError"
    assert ctrl3.in_think is True
    assert ctrl3.stats.fail_closed_count == 1

    # 4. Missing probe function in channel2_only mode MUST fail closed
    cfg_ch2 = DualGateConfig(min_thinking_tokens=64, max_thinking_tokens=1024, confidence_threshold=0.7, mode="channel2_only")
    ctrl4 = DualGateThinkingController(cfg_ch2)
    ctrl4.thinking_tokens = 128
    dec4 = ctrl4.evaluate_step(True, probe_confidence_fn=None)
    assert dec4.action == "fail_closed"
    assert ctrl4.in_think is True
