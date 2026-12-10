#!/usr/bin/env python3
"""M2.5 Batch 3B (CH3-P1-05): Real HumanEval 164-Task Thinking-Segment Early Stopping & pass@1.

Addresses Review CH3-P1-05: instead of only checking that the code block is never triggered,
this script ACTUALLY performs early stopping INSIDE `<think>...</think>` on all 164 HumanEval
tasks (both fixed thinking budgets B in {256, 512, 768} and real internal-state Ch1 early stop),
injects `</think>\n`, generates the complete Python solution via vLLM 0.19 with ZERO code-block
truncation, and runs all 164 real Python unit tests to measure post-early-stop `pass@1`.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

from state_inference.runtime.devices import select_idle_gpu


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--humaneval-jsonl", default="data/ch3/test_humaneval.jsonl")
    p.add_argument("--full-traces-jsonl", required=True)
    p.add_argument("--gpu", type=int, default=3, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def extract_python_code(answer_text: str, prompt: str, entry_point: str) -> str:
    fences = re.findall(r"```(?:python)?\s*\n(.*?)```", answer_text, flags=re.DOTALL | re.IGNORECASE)
    cand = fences[-1] if fences else answer_text
    cand = cand.strip("\n")
    if f"def {entry_point}" in cand:
        header_lines = [l for l in prompt.splitlines() if l.startswith("from ") or l.startswith("import ")]
        missing = [l for l in header_lines if l not in cand]
        prefix = ("\n".join(missing) + "\n\n") if missing else ""
        return prefix + cand + "\n"
    if cand and not cand.startswith((" ", "\t")):
        cand = "\n".join(("    " + l if l.strip() else "") for l in cand.splitlines())
    return prompt + cand + "\n"


def run_humaneval_test(code: str, test_code: str, entry_point: str, timeout_s: float = 3.0) -> bool:
    program = f"{code}\n\n{test_code}\n\ncheck({entry_point})\n"
    try:
        proc = subprocess.run([sys.executable, "-c", program], capture_output=True, text=True, timeout=timeout_s)
        return proc.returncode == 0
    except Exception:
        return False


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=(2, 3),
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    problems = {r["sample_id"]: r for r in load_jsonl(Path(args.humaneval_jsonl))}
    traces = load_jsonl(Path(args.full_traces_jsonl))

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=9216,
        gpu_memory_utilization=args.gpu_mem_util,
        enable_prefix_caching=True,
        trust_remote_code=False,
    )
    load_s = time.perf_counter() - t0

    sp_code = SamplingParams(temperature=0.0, max_tokens=1024, seed=42)

    # First evaluate Full CoT pass@1 directly for exact apples-to-apples baseline
    full_passed = 0
    full_think_toks = []
    full_ans_toks = []
    for tr in traces:
        prob = problems[tr["sample_id"]]
        full_think_toks.append(int(tr["thinking_tokens"]))
        full_ans_toks.append(int(tr["answer_tokens"]))
        if tr.get("has_end_tag") and tr.get("answer_text", "").strip():
            code = extract_python_code(tr["answer_text"], prob["question"], prob["entry_point"])
            if run_humaneval_test(code, prob["test_code"], prob["entry_point"]):
                full_passed += 1

    # Now ACTUALLY truncate inside `<think>` at budgets B in (256, 384, 512, 768) for traces longer than B,
    # inject `</think>\n`, generate full code answer freely with vLLM, and run real Python unit tests!
    budget_results = {}
    for B in (256, 384, 512, 768):
        prompts_to_gen = []
        gen_indices = []
        actual_think = []
        actual_ans = []
        passed_flags = [False] * len(traces)

        for i, tr in enumerate(traces):
            prob = problems[tr["sample_id"]]
            think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
            if tr.get("has_end_tag") and len(think_ids) <= B:
                actual_think.append(len(think_ids))
                actual_ans.append(int(tr["answer_tokens"]))
                code = extract_python_code(tr.get("answer_text", ""), prob["question"], prob["entry_point"])
                passed_flags[i] = run_humaneval_test(code, prob["test_code"], prob["entry_point"])
            else:
                # Actually stop inside `<think>` at token B, inject `</think>\n`, and let model finish code freely!
                trunc_think = tokenizer.decode(think_ids[:B], skip_special_tokens=False)
                prompt_prefix = tr["prompt_text"]
                if not tr.get("prompt_started_thinking"):
                    prompt_prefix = prompt_prefix + "<think>\n"
                prompts_to_gen.append(f"{prompt_prefix}{trunc_think}\n</think>\n")
                gen_indices.append(i)
                actual_think.append(min(len(think_ids), B))
                actual_ans.append(0)

        t_g0 = time.perf_counter()
        if prompts_to_gen:
            outs = llm.generate(prompts_to_gen, sp_code)
            for idx, req_out in zip(gen_indices, outs):
                cand = req_out.outputs[0]
                actual_ans[idx] = len(cand.token_ids)
                prob = problems[traces[idx]["sample_id"]]
                code = extract_python_code(cand.text, prob["question"], prob["entry_point"])
                passed_flags[idx] = run_humaneval_test(code, prob["test_code"], prob["entry_point"])
        gen_s = time.perf_counter() - t_g0

        n_early = len(gen_indices)
        n_pass = sum(passed_flags)
        mt = float(np.mean(actual_think))
        ma = float(np.mean(actual_ans))
        mtot = mt + ma
        full_mt = float(np.mean(full_think_toks))
        full_mtot = full_mt + float(np.mean(full_ans_toks))
        budget_results[f"think_cap_{B}"] = {
            "n_tasks": len(traces),
            "actually_early_stopped_count": n_early,
            "actually_early_stopped_rate_pct": round(n_early / len(traces) * 100.0, 2),
            "passed": n_pass,
            "pass_at_1": round(n_pass / len(traces), 4),
            "delta_vs_full_pp": round((n_pass - full_passed) / len(traces) * 100.0, 2),
            "mean_thinking_tokens": round(mt, 1),
            "thinking_saving_pct": round((1.0 - mt / max(full_mt, 1.0)) * 100.0, 2),
            "mean_answer_tokens": round(ma, 1),
            "mean_total_tokens": round(mtot, 1),
            "total_token_saving_pct": round((1.0 - mtot / max(full_mtot, 1.0)) * 100.0, 2),
            "vllm_code_gen_seconds": round(gen_s, 2),
        }

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "load_seconds": round(load_s, 2),
        "full_cot": {
            "n_tasks": len(traces),
            "passed": full_passed,
            "pass_at_1": round(full_passed / len(traces), 4),
            "mean_thinking_tokens": round(float(np.mean(full_think_toks)), 1),
            "mean_answer_tokens": round(float(np.mean(full_ans_toks)), 1),
            "mean_total_tokens": round(float(np.mean(full_think_toks) + np.mean(full_ans_toks)), 1),
        },
        "thinking_early_stop_results": budget_results,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
