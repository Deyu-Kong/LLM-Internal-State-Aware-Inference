"""Unit tests for Chapter 3 depth hysteresis and adaptive speculative controllers."""
import math

from state_inference.speculative.controller import (
    DepthHysteresisConfig,
    DynamicDraftConfig,
    DynamicDraftLengthController,
    HysteresisDepthController,
    geometric_expected_progress,
)


def test_hysteresis_depth_controller_and_think_checkpoint_guard():
    ctrl = HysteresisDepthController(
        DepthHysteresisConfig(
            ema_beta=0.5,
            enter_threshold=0.80,
            exit_threshold=0.60,
            benefit_window=3,
            min_mean_net_saving_ms=0.0,
        )
    )
    assert ctrl.update_confidence(0.85) is True
    # Slight dip above exit_threshold stays active (hysteresis prevents chattering).
    assert ctrl.update_confidence(0.55) is True  # ema = 0.70 >= 0.60
    # Thinking checkpoint forces full depth even while skip_active is True.
    assert ctrl.update_confidence(0.90, force_full_depth=True) is False
    # Sharp drop pushes EMA below exit_threshold -> deactivates skipping.
    assert ctrl.update_confidence(0.20) is False  # ema = 0.50 < 0.60

    # Negative net savings over window trip auto-fallback bypass.
    ctrl.record_step_saving(saved_ms=0.2, overhead_ms=0.5)
    ctrl.record_step_saving(saved_ms=0.1, overhead_ms=0.5)
    assert ctrl.record_step_saving(saved_ms=0.1, overhead_ms=0.5) is True
    assert ctrl.update_confidence(0.99) is False


def test_dynamic_draft_length_controller_adapts_to_accept_prob():
    costs = {0: 10.0, 2: 12.0, 4: 14.5, 6: 17.5, 8: 21.0}
    ctrl = DynamicDraftLengthController(
        DynamicDraftConfig(candidate_lengths=(0, 2, 4, 6, 8), measured_costs_ms=costs),
        expected_progress_fn=lambda k, feats: geometric_expected_progress(k, feats["pred_accept_prob"]),
    )
    k_low, _ = ctrl.select_draft_length({"pred_accept_prob": 0.05})
    k_mid, _ = ctrl.select_draft_length({"pred_accept_prob": 0.60})
    k_high, _ = ctrl.select_draft_length({"pred_accept_prob": 0.92})
    assert k_low == 0
    assert k_low < k_mid <= k_high
    assert math.isclose(geometric_expected_progress(4, 1.0), 5.0)
