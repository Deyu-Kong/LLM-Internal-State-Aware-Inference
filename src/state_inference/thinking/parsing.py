"""Thinking-trace parsing, math answer verification, and checkpoint redundancy labeling.

Supports model families with explicit thinking segments:
- qwen3 / qwen3.5: <think> ... </think>
- gemma4: <|channel>thought\n ... <channel|>
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import math
import re
from typing import Literal, Sequence


ModelFamily = Literal["qwen3", "gemma4"]


@dataclass(frozen=True)
class ThinkingParseResult:
    thinking_text: str
    answer_text: str
    has_end_tag: bool
    end_tag: str


def default_thinking_tags(model_family: ModelFamily) -> tuple[str, str]:
    if model_family == "qwen3":
        return ("<think>", "</think>")
    if model_family == "gemma4":
        return ("<|channel>thought", "<channel|>")
    raise ValueError(f"Unsupported model_family: {model_family!r}")


def parse_thinking_response(
    text: str,
    model_family: ModelFamily = "qwen3",
    *,
    prompt_started_thinking: bool = True,
) -> ThinkingParseResult:
    """Split raw generation output into explicit thinking text and final answer text."""
    start_tag, end_tag = default_thinking_tags(model_family)
    raw = text or ""

    if end_tag in raw:
        before, after = raw.split(end_tag, 1)
        if start_tag in before:
            before = before.split(start_tag, 1)[1]
        return ThinkingParseResult(
            thinking_text=before.strip(),
            answer_text=after.strip(),
            has_end_tag=True,
            end_tag=end_tag,
        )

    if start_tag in raw:
        before, after = raw.split(start_tag, 1)
        return ThinkingParseResult(
            thinking_text=after.strip(),
            answer_text="",
            has_end_tag=False,
            end_tag=end_tag,
        )

    if prompt_started_thinking:
        return ThinkingParseResult(
            thinking_text=raw.strip(),
            answer_text="",
            has_end_tag=False,
            end_tag=end_tag,
        )

    return ThinkingParseResult(
        thinking_text="",
        answer_text=raw.strip(),
        has_end_tag=False,
        end_tag=end_tag,
    )


def extract_boxed(text: str) -> str | None:
    """Extract the content of the last balanced \\boxed{...} or \\fbox{...}."""
    if not text:
        return None
    matches = [m.start() for m in re.finditer(r"\\(?:boxed|fbox)\s*\{", text)]
    if not matches:
        return None
    start = matches[-1]
    brace_start = text.find("{", start)
    if brace_start == -1:
        return None
    depth = 0
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1 : idx].strip()
    # Unclosed brace fallback: take up to newline
    tail = text[brace_start + 1 :].splitlines()[0].strip()
    return tail or None


_FINAL_ANSWER_PATTERNS = (
    re.compile(r"####\s*([^\n]+)"),
    re.compile(r"(?:the\s+)?(?:final\s+)?answer(?:\s+is)?\s*[:：=]?\s*\$?([^\n.$]+)", re.IGNORECASE),
)
_NUMBER_RE = re.compile(r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?")


def extract_math_answer(text: str) -> str | None:
    """Extract final math answer conservatively: \\boxed -> Final Answer -> last number."""
    if not text or not text.strip():
        return None
    boxed = extract_boxed(text)
    if boxed:
        return boxed
    for pat in _FINAL_ANSWER_PATTERNS:
        matches = pat.findall(text)
        if matches:
            cand = matches[-1].strip().rstrip(".")
            if cand:
                return cand
    nums = _NUMBER_RE.findall(text)
    if nums:
        return nums[-1].strip()
    return None


def _replace_simple_latex_frac(s: str) -> str:
    """Convert \\frac{a}{b}, \\dfrac{a}{b}, \\tfrac{a}{b} (non-nested) into (a)/(b)."""
    prev = None
    out = s
    pat = re.compile(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    while prev != out:
        prev = out
        out = pat.sub(r"(\1)/(\2)", out)
    return out


def normalize_math_answer(ans: str | None) -> str:
    """Normalize LaTeX/whitespace/formatting for deterministic math equivalence checks."""
    if ans is None:
        return ""
    s = str(ans).strip()
    # Unwrap outer \boxed{...} or \fbox{...} if present
    inner_boxed = extract_boxed(s)
    if inner_boxed is not None and (s.startswith("\\boxed") or s.startswith("\\fbox")):
        s = inner_boxed
    s = s.replace("\u2212", "-").replace("−", "-")
    s = s.strip("$").strip()
    s = re.sub(r"\\text\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\s*\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\textbf\s*\{([^{}]*)\}", r"\1", s)
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\%", "%").replace("\\$", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    # Normalize degree notation (e.g., 90^\circ, 90^{\circ}, 90° -> 90)
    s = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", s)
    s = re.sub(r"\^\s*\\circ", "", s)
    s = s.replace("\\circ", "").replace("°", "")
    s = re.sub(r"\s+", "", s)
    # Strip simple LHS variable assignment like DE=\sqrt{51} or x=5
    if s.count("=") == 1:
        lhs, rhs = s.split("=", 1)
        if rhs and re.fullmatch(r"[A-Za-z\\][A-Za-z0-9_{}()\\]*", lhs):
            s = rhs
    s = s.rstrip(".")
    # Remove thousands commas inside pure numbers, e.g. 1,234 -> 1234
    if re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _try_parse_numeric(norm: str) -> float | None:
    if not norm:
        return None
    s = norm.rstrip("%")
    # Remove outer parentheses if balanced
    if s.startswith("(") and s.endswith(")"):
        inner = s[1:-1]
        if inner.count("(") == inner.count(")"):
            s = inner
    s_frac = _replace_simple_latex_frac(s)
    # Pure fraction like (a)/(b) or a/b
    m = re.fullmatch(r"\(?([+-]?\d+(?:\.\d+)?)\)?/\(?([+-]?\d+(?:\.\d+)?)\)?", s_frac)
    if m:
        num, den = Decimal(m.group(1)), Decimal(m.group(2))
        if den == 0:
            return None
        return float(num / den)
    try:
        return float(Decimal(s_frac))
    except (InvalidOperation, ValueError):
        pass
    try:
        return float(Fraction(s_frac))
    except (ValueError, ZeroDivisionError):
        return None


def answers_equivalent(pred: str | None, ref: str | None, *, tol: float = 1e-6) -> bool:
    """Check whether predicted and reference math answers are mathematically equivalent."""
    np = normalize_math_answer(pred)
    nr = normalize_math_answer(ref)
    if not np or not nr:
        return False
    if np == nr:
        return True
    # Strip leading zeros for pure integers (e.g. AIME "033" vs "33")
    if re.fullmatch(r"[+-]?\d+", np) and re.fullmatch(r"[+-]?\d+", nr):
        return int(np) == int(nr)
    vp = _try_parse_numeric(np)
    vr = _try_parse_numeric(nr)
    if vp is not None and vr is not None:
        if math.isfinite(vp) and math.isfinite(vr):
            if math.isclose(vp, vr, rel_tol=tol, abs_tol=tol):
                return True
    # Try simple fraction string normalization (e.g. \frac{1}{2} vs 1/2)
    fp = _replace_simple_latex_frac(np)
    fr = _replace_simple_latex_frac(nr)
    if fp == fr:
        return True
    return False


@dataclass(frozen=True)
class ConvergenceLabelResult:
    first_converged_idx: int | None
    y_red_self: list[int]
    y_red_safe: list[int]
    erroneous_convergence: bool


def compute_convergence_labels(
    checkpoint_answers: Sequence[str | None],
    final_answer: str | None,
    final_answer_correct: bool,
) -> ConvergenceLabelResult:
    """Compute per-checkpoint redundancy labels from prefix-probed answers.

    A checkpoint k is marked converged (y_red_self[k] = 1) iff for every
    checkpoint j >= k, the probed answer matches the trace's own final_answer
    (i.e. the reasoning has stabilized and no subsequent answer flip occurs).
    y_red_safe[k] = 1 iff y_red_self[k] == 1 and final_answer_correct is True.
    """
    n = len(checkpoint_answers)
    if n == 0 or not final_answer:
        return ConvergenceLabelResult(
            first_converged_idx=None,
            y_red_self=[0] * n,
            y_red_safe=[0] * n,
            erroneous_convergence=False,
        )

    matches = [answers_equivalent(ans, final_answer) for ans in checkpoint_answers]
    first_idx: int | None = None
    for k in range(n):
        if all(matches[k:]):
            first_idx = k
            break

    if first_idx is None:
        y_self = [0] * n
    else:
        y_self = [1 if i >= first_idx else 0 for i in range(n)]

    y_safe = [v if final_answer_correct else 0 for v in y_self]
    err_conv = (first_idx is not None) and (not final_answer_correct)
    return ConvergenceLabelResult(
        first_converged_idx=first_idx,
        y_red_self=y_self,
        y_red_safe=y_safe,
        erroneous_convergence=err_conv,
    )
