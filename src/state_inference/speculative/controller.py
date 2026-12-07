"""Depth-skipping hysteresis controller and adaptive speculative draft-length controller.

Implements the control logic in Chapter 3, Section 3.3 (Equations eq:ema-conf,
eq:net-speedup, and eq:spec-k-opt; Algorithm 1).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Callable, Mapping, Sequence


@dataclass(frozen=True)
class DepthHysteresisConfig:
    ema_beta: float = 0.5
    enter_threshold: float = 0.80
    exit_threshold: float = 0.60
    benefit_window: int = 32
    min_mean_net_saving_ms: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 < self.ema_beta <= 1.0:
            raise ValueError("ema_beta must be in (0, 1]")
        if not 0.0 <= self.exit_threshold < self.enter_threshold <= 1.0:
            raise ValueError("Require 0 <= exit_threshold < enter_threshold <= 1")
        if self.benefit_window < 1:
            raise ValueError("benefit_window must be positive")


class HysteresisDepthController:
    """EMA + hysteresis controller with negative-condition auto-fallback."""

    def __init__(self, config: DepthHysteresisConfig):
        self.config = config
        self.ema_conf: float | None = None
        self.skip_active: bool = False
        self.bypassed: bool = False
        self._net_savings: deque[float] = deque(maxlen=config.benefit_window)

    def update_confidence(self, raw_confidence: float, *, force_full_depth: bool = False) -> bool:
        """Return True iff layer skipping should be triggered for the current checkpoint."""
        if not math.isfinite(raw_confidence) or not 0.0 <= raw_confidence <= 1.0:
            raise ValueError("raw_confidence must be in [0, 1]")
        if self.ema_conf is None:
            self.ema_conf = raw_confidence
        else:
            b = self.config.ema_beta
            self.ema_conf = b * raw_confidence + (1.0 - b) * self.ema_conf

        if force_full_depth or self.bypassed:
            return False

        if not self.skip_active and self.ema_conf >= self.config.enter_threshold:
            self.skip_active = True
        elif self.skip_active and self.ema_conf < self.config.exit_threshold:
            self.skip_active = False
        return self.skip_active

    def record_step_saving(self, saved_ms: float, overhead_ms: float) -> bool:
        """Track net latency saving; trip fallback switch if window mean turns negative."""
        net = saved_ms - overhead_ms
        self._net_savings.append(net)
        if len(self._net_savings) >= self.config.benefit_window:
            mean_net = sum(self._net_savings) / len(self._net_savings)
            if mean_net < self.config.min_mean_net_saving_ms:
                self.bypassed = True
                self.skip_active = False
        return self.bypassed


@dataclass(frozen=True)
class DynamicDraftConfig:
    candidate_lengths: tuple[int, ...] = (0, 2, 4, 6, 8)
    measured_costs_ms: Mapping[int, float] | None = None

    def __post_init__(self) -> None:
        if not self.candidate_lengths or any(k < 0 for k in self.candidate_lengths):
            raise ValueError("candidate_lengths must contain non-negative integers")
        if self.measured_costs_ms is not None:
            for k in self.candidate_lengths:
                if k not in self.measured_costs_ms or self.measured_costs_ms[k] <= 0:
                    raise ValueError(f"Positive measured cost required for k={k}")


class DynamicDraftLengthController:
    """Throughput-optimal adaptive draft length selector (Equation eq:spec-k-opt).

    Strictly selects draft length k* only; never modifies target verification
    or lossless residual sampling semantics.
    """

    def __init__(
        self,
        config: DynamicDraftConfig,
        expected_progress_fn: Callable[[int, Mapping[str, float]], float],
    ):
        self.config = config
        self.expected_progress_fn = expected_progress_fn
        self._costs = (
            dict(config.measured_costs_ms)
            if config.measured_costs_ms is not None
            else {k: 1.0 + 0.12 * k for k in config.candidate_lengths}
        )

    def select_draft_length(self, state_features: Mapping[str, float]) -> tuple[int, dict[int, float]]:
        scores: dict[int, float] = {}
        best_k = self.config.candidate_lengths[0]
        best_score = -math.inf
        for k in self.config.candidate_lengths:
            prog = float(self.expected_progress_fn(k, state_features))
            if not math.isfinite(prog) or prog <= 0.0:
                raise ValueError(f"Expected progress for k={k} must be finite and positive")
            tps_score = prog / self._costs[k]
            scores[k] = tps_score
            if tps_score > best_score:
                best_score = tps_score
                best_k = k
        return best_k, scores


def geometric_expected_progress(k: int, accept_prob: float) -> float:
    """Standard geometric expected tokens per round: (1 - p^(k+1)) / (1 - p)."""
    if k == 0:
        return 1.0
    p = max(0.0, min(1.0, float(accept_prob)))
    if math.isclose(p, 1.0, abs_tol=1e-9):
        return float(k + 1)
    return (1.0 - p ** (k + 1)) / (1.0 - p)
