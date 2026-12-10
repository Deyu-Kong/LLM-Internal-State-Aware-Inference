"""Dual-gate adaptive early stopping controller (Chapter 3, Algorithm 2)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Callable, Literal


AblationMode = Literal[
    "dual_gate",
    "channel1_only",
    "channel2_only",
    "static_budget",
    "full_cot",
]


@dataclass(frozen=True)
class DualGateConfig:
    min_thinking_tokens: int = 128
    max_thinking_tokens: int = 4096
    confirm_window: int = 2
    redundancy_threshold: float = 0.70
    confidence_threshold: float = 0.65
    mode: AblationMode = "dual_gate"
    end_think_token: str = "</think>"

    def __post_init__(self) -> None:
        if self.min_thinking_tokens < 0 or self.max_thinking_tokens < 1:
            raise ValueError("Invalid thinking token bounds")
        if self.min_thinking_tokens > self.max_thinking_tokens:
            raise ValueError("min_thinking_tokens cannot exceed max_thinking_tokens")
        if self.confirm_window < 1:
            raise ValueError("confirm_window must be at least 1")
        if not 0.0 <= self.redundancy_threshold <= 1.0:
            raise ValueError("redundancy_threshold must be in [0, 1]")
        if not 0.0 <= self.confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be in [0, 1]")


@dataclass(frozen=True)
class DualGateDecision:
    action: Literal["continue", "early_stop", "budget_stop", "intercept_risk", "fail_closed"]
    inject_text: str | None = None
    gate1_triggered: bool = False
    gate2_called: bool = False
    gate2_passed: bool | None = None
    fail_closed_reason: str | None = None
    redundancy_score: float | None = None
    calibrated_confidence: float | None = None


@dataclass
class DualGateStats:
    checkpoints_evaluated: int = 0
    gate1_hits: int = 0
    gate2_calls: int = 0
    risk_interceptions: int = 0
    fail_closed_count: int = 0
    stopped_reason: str | None = None
    stopped_at_thinking_token: int | None = None
    events: list[dict] = field(default_factory=list)


class DualGateThinkingController:
    """State machine implementing Algorithm 2 with ablation modes."""

    def __init__(self, config: DualGateConfig):
        self.config = config
        self.in_think: bool = True
        self.thinking_tokens: int = 0
        self.consecutive_hits: int = 0
        self.stats = DualGateStats()

    def observe_token(self, token_text: str) -> None:
        """Update explicit thinking segment state without perturbing generation."""
        if not self.in_think:
            return
        if self.config.end_think_token in token_text:
            self.in_think = False
            self.stats.stopped_reason = self.stats.stopped_reason or "natural_end_think"
            self.stats.stopped_at_thinking_token = self.thinking_tokens
            return
        self.thinking_tokens += 1

    def evaluate_step(
        self,
        is_checkpoint: bool,
        redundancy_fn: Callable[[], float] | None = None,
        probe_confidence_fn: Callable[[], float] | None = None,
    ) -> DualGateDecision:
        """Evaluate early stopping strictly inside the explicit thinking segment."""
        if not self.in_think or self.config.mode == "full_cot":
            return DualGateDecision(action="continue")

        if self.thinking_tokens >= self.config.max_thinking_tokens:
            self.in_think = False
            self.stats.stopped_reason = "budget_stop"
            self.stats.stopped_at_thinking_token = self.thinking_tokens
            return DualGateDecision(action="budget_stop", inject_text=self.config.end_think_token)

        if self.config.mode == "static_budget" or not is_checkpoint:
            return DualGateDecision(action="continue")

        self.stats.checkpoints_evaluated += 1

        if self.config.mode == "channel2_only":
            if self.thinking_tokens < self.config.min_thinking_tokens:
                return DualGateDecision(action="continue")
            if probe_confidence_fn is None:
                self.stats.fail_closed_count += 1
                return DualGateDecision(action="fail_closed", fail_closed_reason="missing_probe_fn")
            self.stats.gate2_calls += 1
            try:
                raw_conf = probe_confidence_fn()
            except Exception as exc:
                self.stats.fail_closed_count += 1
                return DualGateDecision(
                    action="fail_closed",
                    gate2_called=True,
                    gate2_passed=False,
                    fail_closed_reason=f"probe_error:{type(exc).__name__}",
                )
            if raw_conf is None or not math.isfinite(float(raw_conf)):
                self.stats.fail_closed_count += 1
                return DualGateDecision(
                    action="fail_closed",
                    gate2_called=True,
                    gate2_passed=False,
                    fail_closed_reason="missing_or_nonfinite_confidence",
                )
            conf = float(raw_conf)
            passed = conf >= self.config.confidence_threshold
            if passed:
                self.in_think = False
                self.stats.stopped_reason = "channel2_early_stop"
                self.stats.stopped_at_thinking_token = self.thinking_tokens
                return DualGateDecision(
                    action="early_stop",
                    inject_text=self.config.end_think_token,
                    gate2_called=True,
                    gate2_passed=True,
                    calibrated_confidence=conf,
                )
            return DualGateDecision(
                action="continue",
                gate2_called=True,
                gate2_passed=False,
                calibrated_confidence=conf,
            )

        if redundancy_fn is None:
            raise ValueError("redundancy_fn is required for channel1_only / dual_gate modes")
        r_score = float(redundancy_fn())
        if r_score >= self.config.redundancy_threshold:
            self.consecutive_hits += 1
        else:
            self.consecutive_hits = 0

        gate1 = (
            self.thinking_tokens >= self.config.min_thinking_tokens
            and self.consecutive_hits >= self.config.confirm_window
        )
        if not gate1:
            return DualGateDecision(
                action="continue",
                gate1_triggered=False,
                redundancy_score=r_score,
            )

        self.stats.gate1_hits += 1

        if self.config.mode == "channel1_only":
            self.in_think = False
            self.stats.stopped_reason = "channel1_early_stop"
            self.stats.stopped_at_thinking_token = self.thinking_tokens
            return DualGateDecision(
                action="early_stop",
                inject_text=self.config.end_think_token,
                gate1_triggered=True,
                redundancy_score=r_score,
            )

        # Dual-gate mode: invoke Channel 2 active KV probe on demand (strictly fail-closed).
        if probe_confidence_fn is None:
            self.stats.fail_closed_count += 1
            self.consecutive_hits = 0
            return DualGateDecision(
                action="fail_closed",
                gate1_triggered=True,
                gate2_called=False,
                gate2_passed=False,
                fail_closed_reason="missing_probe_fn",
                redundancy_score=r_score,
            )
        self.stats.gate2_calls += 1
        try:
            raw_conf = probe_confidence_fn()
        except Exception as exc:
            self.stats.fail_closed_count += 1
            self.consecutive_hits = 0
            return DualGateDecision(
                action="fail_closed",
                gate1_triggered=True,
                gate2_called=True,
                gate2_passed=False,
                fail_closed_reason=f"probe_error:{type(exc).__name__}",
                redundancy_score=r_score,
            )
        if raw_conf is None or not math.isfinite(float(raw_conf)):
            self.stats.fail_closed_count += 1
            self.consecutive_hits = 0
            return DualGateDecision(
                action="fail_closed",
                gate1_triggered=True,
                gate2_called=True,
                gate2_passed=False,
                fail_closed_reason="missing_or_nonfinite_confidence",
                redundancy_score=r_score,
            )
        conf = float(raw_conf)
        gate2 = conf >= self.config.confidence_threshold
        self.stats.events.append(
            {
                "thinking_tokens": self.thinking_tokens,
                "redundancy_score": r_score,
                "calibrated_confidence": conf,
                "gate2_passed": gate2,
            }
        )
        if gate2:
            self.in_think = False
            self.stats.stopped_reason = "dual_gate_early_stop"
            self.stats.stopped_at_thinking_token = self.thinking_tokens
            return DualGateDecision(
                action="early_stop",
                inject_text=self.config.end_think_token,
                gate1_triggered=True,
                gate2_called=True,
                gate2_passed=True,
                redundancy_score=r_score,
                calibrated_confidence=conf,
            )

        # Gate 2 intercepts likely erroneous spinning / dead-end loop.
        self.stats.risk_interceptions += 1
        self.consecutive_hits = 0
        return DualGateDecision(
            action="intercept_risk",
            gate1_triggered=True,
            gate2_called=True,
            gate2_passed=False,
            redundancy_score=r_score,
            calibrated_confidence=conf,
        )
