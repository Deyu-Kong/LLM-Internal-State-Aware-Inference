"""Long-thinking checkpoint triggers and dual-gate early stopping (Section 3.4)."""
from .checkpoints import (
    CheckpointTrigger,
    FixedTokenStrideTrigger,
    ParagraphBoundaryTrigger,
    ReflectionAnchorTrigger,
    build_checkpoint_trigger,
)
from .dual_gate import DualGateConfig, DualGateDecision, DualGateThinkingController
from .parsing import (
    ConvergenceLabelResult,
    ThinkingParseResult,
    answers_equivalent,
    compute_convergence_labels,
    extract_boxed,
    extract_math_answer,
    normalize_math_answer,
    parse_thinking_response,
)

__all__ = [
    "CheckpointTrigger",
    "ConvergenceLabelResult",
    "DualGateConfig",
    "DualGateDecision",
    "DualGateThinkingController",
    "FixedTokenStrideTrigger",
    "ParagraphBoundaryTrigger",
    "ReflectionAnchorTrigger",
    "ThinkingParseResult",
    "answers_equivalent",
    "build_checkpoint_trigger",
    "compute_convergence_labels",
    "extract_boxed",
    "extract_math_answer",
    "normalize_math_answer",
    "parse_thinking_response",
]
