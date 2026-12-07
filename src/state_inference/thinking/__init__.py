"""Long-thinking checkpoint triggers and dual-gate early stopping (Section 3.4)."""
from .checkpoints import (
    CheckpointTrigger,
    FixedTokenStrideTrigger,
    ParagraphBoundaryTrigger,
    ReflectionAnchorTrigger,
    build_checkpoint_trigger,
)
from .dual_gate import DualGateConfig, DualGateDecision, DualGateThinkingController

__all__ = [
    "CheckpointTrigger",
    "DualGateConfig",
    "DualGateDecision",
    "DualGateThinkingController",
    "FixedTokenStrideTrigger",
    "ParagraphBoundaryTrigger",
    "ReflectionAnchorTrigger",
    "build_checkpoint_trigger",
]
