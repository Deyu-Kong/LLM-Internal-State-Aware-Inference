"""Unit tests for Ch3 benchmark splitting, thinking parsing, and convergence labeling."""
from state_inference.data.ch3_benchmarks import build_ch3_splits
from state_inference.thinking.parsing import (
    answers_equivalent,
    compute_convergence_labels,
    extract_boxed,
    extract_math_answer,
    parse_thinking_response,
)


def test_extract_boxed_nested_braces():
    text = r"First try \boxed{3}, wait actually \boxed{\frac{1}{2} + \sqrt{2}}."
    assert extract_boxed(text) == r"\frac{1}{2} + \sqrt{2}"
    assert extract_math_answer("Therefore the final answer is 42.") == "42"
    assert extract_math_answer("steps\n#### 1,250") == "1,250"


def test_probe_boxed_completion_and_checkpoint_positions():
    import runpy
    from pathlib import Path

    mod = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/collect_ch3_rollouts.py"))
    ext = mod["extract_probe_boxed_completion"]
    sel = mod["select_checkpoint_positions"]
    assert ext(r"\frac{1}{2}}.") == r"\frac{1}{2}"
    assert ext("390}") == "390"
    assert sel(300, stride=128, max_checkpoints=16) == [128, 256, 300]
    pos_long = sel(4096, stride=128, max_checkpoints=16)
    assert len(pos_long) == 16 and pos_long[0] == 128 and pos_long[-1] == 4096


def test_answers_equivalent():
    assert answers_equivalent("033", "33")
    assert answers_equivalent(r"\dfrac{1}{2}", "0.5")
    assert answers_equivalent(r"\left( 3, \frac{\pi}{2} \right)", r"(3,\frac{\pi}{2})")
    assert answers_equivalent("1,200", "1200.0")
    assert answers_equivalent(r"DE = \sqrt{51}", r"\sqrt{51}")
    assert answers_equivalent(r"90^\circ", "90")
    assert answers_equivalent(r"\boxed{(3, \frac{\pi}{2})}", r"\left( 3, \frac{\pi}{2} \right)")
    assert not answers_equivalent("12", "13")
    assert not answers_equivalent(None, "12")


def test_parse_thinking_response_qwen3_and_gemma4():
    # Prompt already ended with <think>\n
    q = parse_thinking_response("Step 1: 2+2=4.\n</think>\n\\boxed{4}", model_family="qwen3")
    assert q.has_end_tag is True
    assert q.thinking_text == "Step 1: 2+2=4."
    assert q.answer_text == r"\boxed{4}"

    # Full tags included in output
    g = parse_thinking_response(
        "<|channel>thought\nLet us check 3*5=15.<channel|>The answer is \\boxed{15}.",
        model_family="gemma4",
    )
    assert g.has_end_tag is True
    assert g.thinking_text == "Let us check 3*5=15."
    assert g.answer_text == r"The answer is \boxed{15}."

    # Truncated before end tag
    t = parse_thinking_response("Still thinking without closing", model_family="qwen3")
    assert t.has_end_tag is False
    assert t.thinking_text == "Still thinking without closing"
    assert t.answer_text == ""


def test_compute_convergence_labels_correct_and_erroneous():
    # Converged at index 2 (after an earlier flip at index 1) and final is correct
    res_ok = compute_convergence_labels(["10", "12", "42", "42", "42"], "42", True)
    assert res_ok.first_converged_idx == 2
    assert res_ok.y_red_self == [0, 0, 1, 1, 1]
    assert res_ok.y_red_safe == [0, 0, 1, 1, 1]
    assert res_ok.erroneous_convergence is False

    # Erroneous spinning: converged to wrong answer "99" -> y_red_self=1 but y_red_safe=0!
    res_err = compute_convergence_labels(["99", "99", "99"], "99", False)
    assert res_err.first_converged_idx == 0
    assert res_err.y_red_self == [1, 1, 1]
    assert res_err.y_red_safe == [0, 0, 0]
    assert res_err.erroneous_convergence is True


def test_build_ch3_splits_enforces_zero_leakage():
    raw = {
        "gsm8k_test": [{"question": f"Test GSM8K Q{i}?", "answer": f"calc\n#### {i}"} for i in range(10)],
        # Include an intentional duplicate of Test GSM8K Q0 in train to verify quarantine!
        "gsm8k_train": (
            [{"question": "Test GSM8K Q0?", "answer": "dup\n#### 0"}]
            + [{"question": f"Train GSM8K Q{i}?", "answer": f"calc\n#### {i}"} for i in range(20)]
        ),
        "math500": [
            {"problem": f"Test MATH L{lvl} #{i}", "solution": f"\\boxed{{{i}}}", "answer": str(i), "subject": "Alg", "level": str(lvl), "unique_id": f"m{lvl}_{i}"}
            for lvl in range(1, 6)
            for i in range(3)
        ],
        "math_train": (
            [{"problem": "Test MATH L1 #0", "level": "Level 1", "solution": r"\boxed{0}", "type": "Alg"}]
            + [
                {"problem": f"Train MATH L{lvl} #{i}", "level": f"Level {lvl}", "solution": f"\\boxed{{{i}}}", "type": "Alg"}
                for lvl in range(1, 6)
                for i in range(10)
            ]
        ),
        "aime24": [{"ID": f"24-{i}", "Problem": f"AIME24 #{i}", "Solution": "sol", "Answer": str(i)} for i in range(3)],
        "aime25": [{"id": str(i), "problem": f"AIME25 #{i}", "answer": str(i)} for i in range(3)],
        "humaneval": [{"task_id": f"HumanEval/{i}", "prompt": f"def f{i}(): pass", "canonical_solution": "return 1", "test": "assert True", "entry_point": f"f{i}"} for i in range(4)],
    }
    splits, audit = build_ch3_splits(
        raw,
        seed=42,
        gsm8k_train_pool=15,
        math_train_per_level=6,
        calibration_fraction=0.30,
        gsm8k_core_eval_size=6,
    )
    assert audit["cross_split_overlap"] == 0
    assert audit["quarantined_counts"]["gsm8k_train_test_overlap"] == 1
    assert audit["quarantined_counts"]["math_train_test_overlap"] == 1
    assert len(splits["preflight_20"]) == 20
    train_q = {r["question_hash"] for r in splits["train"]}
    cal_q = {r["question_hash"] for r in splits["calibration"]}
    test_q = {r["question_hash"] for k in ("test_gsm8k", "test_math500", "test_aime", "test_humaneval") for r in splits[k]}
    assert not (train_q & cal_q)
    assert not ((train_q | cal_q) & test_q)
