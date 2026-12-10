"""Candidate thinking checkpoint boundary triggers (Chapter 3, Section 3.4.2)."""
from __future__ import annotations

from abc import ABC, abstractmethod
import re


DEFAULT_REFLECTION_PATTERNS = (
    r"\bwait\b",
    r"\blet me double[- ]?check\b",
    r"\balternatively\b",
    r"\bhold on\b",
    r"\blet'?s verify\b",
    r"\bdouble check\b",
)


class CheckpointTrigger(ABC):
    """Interface for deciding whether the current thinking step is a checkpoint."""

    name: str

    @abstractmethod
    def should_trigger(self, thinking_tokens: int, recent_text: str) -> bool:
        """Return True if step `thinking_tokens` should evaluate early-stopping."""

    @abstractmethod
    def reset(self) -> None:
        """Reset per-request internal counters."""


class FixedTokenStrideTrigger(CheckpointTrigger):
    """Trigger every fixed `stride` thinking tokens (aligned with KV page blocks)."""

    name = "fixed_stride"

    def __init__(self, stride: int = 64):
        if stride < 1:
            raise ValueError("stride must be positive")
        self.stride = stride
        self._last_trigger = 0

    def reset(self) -> None:
        self._last_trigger = 0

    def should_trigger(self, thinking_tokens: int, recent_text: str) -> bool:
        if thinking_tokens > 0 and thinking_tokens - self._last_trigger >= self.stride:
            self._last_trigger = thinking_tokens
            return True
        return False


class ParagraphBoundaryTrigger(CheckpointTrigger):
    """Trigger on natural paragraph / double-newline boundaries with min spacing."""

    name = "paragraph_boundary"

    def __init__(self, min_tokens: int = 24):
        if min_tokens < 1:
            raise ValueError("min_tokens must be positive")
        self.min_tokens = min_tokens
        self._last_trigger = 0

    def reset(self) -> None:
        self._last_trigger = 0

    def should_trigger(self, thinking_tokens: int, recent_text: str) -> bool:
        if thinking_tokens - self._last_trigger < self.min_tokens:
            return False
        if "\n\n" in recent_text or recent_text.endswith("\n"):
            self._last_trigger = thinking_tokens
            return True
        return False


class ReflectionAnchorTrigger(CheckpointTrigger):
    """Trigger on paragraph boundaries or reflection transition anchors."""

    name = "reflection_anchor"

    def __init__(self, min_tokens: int = 24, patterns: tuple[str, ...] = DEFAULT_REFLECTION_PATTERNS):
        if min_tokens < 1:
            raise ValueError("min_tokens must be positive")
        self.min_tokens = min_tokens
        self._regex = re.compile("|".join(patterns), flags=re.IGNORECASE)
        self._last_trigger = 0

    def reset(self) -> None:
        self._last_trigger = 0

    def should_trigger(self, thinking_tokens: int, recent_text: str) -> bool:
        if thinking_tokens - self._last_trigger < self.min_tokens:
            return False
        if "\n\n" in recent_text or self._regex.search(recent_text):
            self._last_trigger = thinking_tokens
            return True
        return False


def build_checkpoint_trigger(kind: str, **kwargs) -> CheckpointTrigger:
    registry = {
        "fixed_stride": FixedTokenStrideTrigger,
        "paragraph_boundary": ParagraphBoundaryTrigger,
        "reflection_anchor": ReflectionAnchorTrigger,
    }
    if kind not in registry:
        raise ValueError(f"Unknown checkpoint trigger kind: {kind!r}")
    return registry[kind](**kwargs)


def compute_causal_checkpoint_mask_from_token_ids(
    token_ids: list[int],
    ckpt_positions: list[int],
    decode_fn,
    trigger_kind: str,
    *,
    min_tokens: int = 24,
) -> list[bool]:
    """Strictly causal checkpoint eligibility mask using ONLY prefix `token_ids[:pos]`.

    Never reads `len(token_ids)` (future total length) or any token index >= `pos`.
    For incremental decoding, decodes `token_ids[:pos]` and takes the exact incremental
    text delta `cur_text[len(prev_text):]` (falling back to slice decode if prefix changed
    due to multi-byte UTF-8 boundary) so multi-byte / LaTeX / cross-token newlines match
    true online token-by-token streaming.
    """
    if trigger_kind == "fixed_stride_128":
        return [True] * len(ckpt_positions)
    if trigger_kind == "fixed_stride_256":
        return [pos % 256 == 0 for pos in ckpt_positions]

    trig = build_checkpoint_trigger(
        "paragraph_boundary" if trigger_kind == "paragraph_boundary" else "reflection_anchor",
        min_tokens=min_tokens,
    )
    eligible: list[bool] = []
    prev_text = ""
    prev_pos = 0
    for pos in ckpt_positions:
        if pos <= prev_pos:
            eligible.append(False)
            continue
        # Strictly causal slice: ONLY tokens in [0, pos) are ever inspected.
        prefix_ids = token_ids[:pos]
        cur_text = decode_fn(prefix_ids)
        if cur_text.startswith(prev_text):
            delta_text = cur_text[len(prev_text) :]
        else:
            delta_text = decode_fn(token_ids[prev_pos:pos])
        fired = trig.should_trigger(pos, delta_text)
        eligible.append(fired)
        prev_text = cur_text
        prev_pos = pos
    return eligible
