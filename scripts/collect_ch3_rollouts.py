#!/usr/bin/env python3
"""M1 Step 2: On-policy long-thinking rollout generation and automatic checkpoint labeling.

Supports single split (--input-jsonl) or multi-split batch (--jobs) in a single vLLM load:
  Stage A: Generate full thinking traces and grade final answers (y_corr).
           Strictly requires closing thinking tag before accepting a final answer.
  Stage B: Probe intermediate thinking checkpoints via prefix truncation + closing tag
           injection to label answer convergence / thinking redundancy (y_red_self, y_red_safe)
           and identify erroneous convergence cases.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time

from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.parsing import (
    answers_equivalent,
    compute_convergence_labels,
    default_thinking_tags,
    extract_math_answer,
    parse_thinking_response,
)


MATH_SYSTEM_PROMPT = (
    "You are a careful mathematical problem solver. "
    "Reason step by step, and present your final answer inside \\boxed{...}."
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--input-jsonl", default=None, help="Single input split JSONL path")
    p.add_argument(
        "--jobs",
        nargs="+",
        default=None,
        help="Multi-split specs in one vLLM load: name:path:num_samples:core_eval_only(0|1)[:skip_probe(0|1)]",
    )
    p.add_argument("--output-dir", default="results/runs/ch3-m1-rollouts")
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--allow-any-gpu", action="store_true")
    p.add_argument("--min-free-mib", type=int, default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), required=True)
    p.add_argument("--limit", type=int, default=None, help="Optional cap on questions per job")
    p.add_argument("--core-eval-only", action="store_true", help="Filter single input to core_eval==True")
    p.add_argument("--num-samples", type=int, default=1, help="Rollouts per question (K) for --input-jsonl")
    p.add_argument("--temperature", type=float, default=0.6, help="Recommended 0.6 for Qwen3.5/Gemma4 thinking")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--presence-penalty", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=8192)
    p.add_argument("--max-model-len", type=int, default=10240)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    p.add_argument("--enforce-eager", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint-stride", type=int, default=128)
    p.add_argument("--max-checkpoints", type=int, default=16)
    p.add_argument("--probe-max-tokens", type=int, default=48)
    p.add_argument("--skip-checkpoint-probe", action="store_true")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_prompt(tokenizer, record: dict, model_family: str) -> tuple[str, bool]:
    """Render chat prompt with thinking enabled; returns (prompt_text, prompt_started_thinking)."""
    if record.get("task_type") == "code":
        user_msg = (
            "Complete the following Python function accurately. "
            "Provide the complete implementation inside a ```python code block.\n\n"
            + record["question"]
        )
        messages = [{"role": "user", "content": user_msg}]
    else:
        user_msg = (
            "Solve the following math problem step by step and put your final answer "
            "inside \\boxed{}.\n\nProblem:\n"
            + record["question"]
        )
        messages = [
            {"role": "system", "content": MATH_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
        )
    except TypeError:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    start_tag, _ = default_thinking_tags(model_family)
    prompt_started = rendered.rstrip().endswith(start_tag)
    return rendered, prompt_started


def select_checkpoint_positions(total_thinking_tokens: int, stride: int, max_checkpoints: int) -> list[int]:
    """Choose deterministic thinking token positions for prefix convergence probing."""
    if total_thinking_tokens < stride:
        return [total_thinking_tokens] if total_thinking_tokens > 0 else []
    raw = list(range(stride, total_thinking_tokens + 1, stride))
    if raw[-1] != total_thinking_tokens:
        raw.append(total_thinking_tokens)
    if len(raw) <= max_checkpoints:
        return raw
    idxs = sorted({round(i * (len(raw) - 1) / (max_checkpoints - 1)) for i in range(max_checkpoints)})
    return [raw[i] for i in idxs]


def build_probe_prompt(
    base_prompt: str,
    thinking_prefix: str,
    model_family: str,
    prompt_started_thinking: bool,
) -> str:
    start_tag, end_tag = default_thinking_tags(model_family)
    prefix = thinking_prefix if prompt_started_thinking else f"{start_tag}\n{thinking_prefix}"
    return f"{base_prompt}{prefix}\n{end_tag}\n\nTherefore, the final answer is \\boxed{{"


def extract_probe_boxed_completion(text: str) -> str | None:
    """Extract answer from completion that begins right after `\\boxed{`."""
    if not text:
        return None
    depth = 1
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                cand = text[:i].strip()
                return cand if cand else None
    return extract_math_answer(text)


def parse_job_specs(args: argparse.Namespace) -> list[dict]:
    if args.jobs:
        jobs = []
        for raw in args.jobs:
            parts = raw.split(":")
            if len(parts) not in (4, 5):
                raise ValueError(f"Invalid --jobs spec {raw!r}; expected name:path:K:core_only[:skip_probe]")
            jobs.append(
                {
                    "name": parts[0],
                    "input_jsonl": parts[1],
                    "num_samples": int(parts[2]),
                    "core_eval_only": parts[3] == "1",
                    "skip_probe": (parts[4] == "1") if len(parts) == 5 else args.skip_checkpoint_probe,
                }
            )
        return jobs
    if not args.input_jsonl:
        raise ValueError("Must provide either --input-jsonl or --jobs")
    return [
        {
            "name": "default",
            "input_jsonl": args.input_jsonl,
            "num_samples": args.num_samples,
            "core_eval_only": args.core_eval_only,
            "skip_probe": args.skip_checkpoint_probe,
        }
    ]


def run_single_job(
    llm,
    tokenizer,
    job: dict,
    out_dir: Path,
    args: argparse.Namespace,
    SamplingParams,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_jsonl(Path(job["input_jsonl"]))
    if job["core_eval_only"]:
        records = [r for r in records if r.get("core_eval", True)]
    if args.limit is not None:
        records = records[: args.limit]

    prompts_meta = [build_prompt(tokenizer, r, args.model_family) for r in records]
    prompts = [p for p, _ in prompts_meta]

    temp = args.temperature
    gen_params = SamplingParams(
        n=job["num_samples"],
        temperature=temp,
        top_p=1.0 if temp == 0.0 else args.top_p,
        top_k=-1 if temp == 0.0 else args.top_k,
        presence_penalty=args.presence_penalty,
        max_tokens=args.max_tokens,
        seed=args.seed,
        skip_special_tokens=False,
    )

    t_gen0 = time.perf_counter()
    outputs = llm.generate(prompts, gen_params)
    rollout_seconds = time.perf_counter() - t_gen0

    def _strip_eos(s: str) -> str:
        for tok in ("<|im_end|>", "<turn|>", "<end_of_turn>", "<eos>", "<|endoftext|>"):
            s = s.replace(tok, "")
        return s.strip()

    traces: list[dict] = []
    total_gen_tokens = 0
    for rec, (prompt_text, started_think), req_out in zip(records, prompts_meta, outputs):
        for trace_idx, cand in enumerate(req_out.outputs):
            raw_text = cand.text
            n_total = len(cand.token_ids)
            total_gen_tokens += n_total
            parsed = parse_thinking_response(
                raw_text,
                model_family=args.model_family,
                prompt_started_thinking=started_think,
            )
            clean_thinking = _strip_eos(parsed.thinking_text)
            clean_answer = _strip_eos(parsed.answer_text)
            think_ids = tokenizer.encode(clean_thinking, add_special_tokens=False) if clean_thinking else []
            ans_ids = tokenizer.encode(clean_answer, add_special_tokens=False) if clean_answer else []

            pred_ans = None
            is_correct = None
            if rec.get("task_type") == "math":
                # Strict rule: only extract final_answer when thinking segment closed cleanly.
                if parsed.has_end_tag:
                    pred_ans = extract_math_answer(clean_answer)
                    is_correct = answers_equivalent(pred_ans, rec.get("reference_answer"))
                else:
                    pred_ans = None
                    is_correct = False

            traces.append(
                {
                    "sample_id": rec["sample_id"],
                    "root_id": rec["root_id"],
                    "dataset": rec["dataset"],
                    "task_type": rec.get("task_type", "math"),
                    "level": rec.get("level"),
                    "trace_idx": trace_idx,
                    "prompt_text": prompt_text,
                    "prompt_started_thinking": started_think,
                    "raw_text": raw_text,
                    "thinking_text": clean_thinking,
                    "answer_text": clean_answer,
                    "has_end_tag": parsed.has_end_tag,
                    "truncated": not parsed.has_end_tag,
                    "finish_reason": cand.finish_reason,
                    "total_tokens": n_total,
                    "thinking_tokens": len(think_ids),
                    "answer_tokens": len(ans_ids),
                    "reference_answer": rec.get("reference_answer"),
                    "final_answer": pred_ans,
                    "final_answer_correct": is_correct,
                }
            )

    (out_dir / "traces.jsonl").write_text(
        "".join(json.dumps(t, ensure_ascii=False) + "\n" for t in traces),
        encoding="utf-8",
    )

    probe_seconds = 0.0
    labeled_traces: list[dict] = []
    if not job["skip_probe"]:
        probe_prompts: list[str] = []
        probe_refs: list[tuple[int, int, int]] = []
        for t_i, tr in enumerate(traces):
            if tr["task_type"] != "math" or tr["thinking_tokens"] == 0:
                continue
            think_ids = tokenizer.encode(tr["thinking_text"], add_special_tokens=False)
            positions = select_checkpoint_positions(
                len(think_ids),
                stride=args.checkpoint_stride,
                max_checkpoints=args.max_checkpoints,
            )
            for c_i, pos in enumerate(positions):
                prefix_text = tokenizer.decode(think_ids[:pos], skip_special_tokens=False)
                p_prompt = build_probe_prompt(
                    tr["prompt_text"],
                    prefix_text,
                    args.model_family,
                    tr["prompt_started_thinking"],
                )
                probe_prompts.append(p_prompt)
                probe_refs.append((t_i, c_i, pos))

        if probe_prompts:
            probe_params = SamplingParams(
                temperature=0.0,
                max_tokens=args.probe_max_tokens,
                stop=["\n\n", "<|im_end|>", "<end_of_turn>", "<turn|>"],
            )
            t_p0 = time.perf_counter()
            probe_outs = llm.generate(probe_prompts, probe_params)
            probe_seconds = time.perf_counter() - t_p0

            per_trace_probes: dict[int, list[dict]] = defaultdict(list)
            for (t_i, c_i, pos), out in zip(probe_refs, probe_outs):
                comp_text = out.outputs[0].text
                p_ans = extract_probe_boxed_completion(comp_text)
                per_trace_probes[t_i].append(
                    {
                        "ckpt_idx": c_i,
                        "thinking_token_pos": pos,
                        "probe_completion": comp_text,
                        "probe_answer": p_ans,
                    }
                )

            for t_i, ckpts in sorted(per_trace_probes.items()):
                ckpts.sort(key=lambda x: x["ckpt_idx"])
                tr = traces[t_i]
                conv = compute_convergence_labels(
                    [c["probe_answer"] for c in ckpts],
                    tr["final_answer"],
                    bool(tr["final_answer_correct"]),
                )
                first_tok = (
                    ckpts[conv.first_converged_idx]["thinking_token_pos"]
                    if conv.first_converged_idx is not None
                    else None
                )
                red_ratio = (
                    max(0.0, (tr["thinking_tokens"] - first_tok) / max(tr["thinking_tokens"], 1))
                    if first_tok is not None
                    else 0.0
                )
                for c, ys, ysafe in zip(ckpts, conv.y_red_self, conv.y_red_safe):
                    c["y_red_self"] = ys
                    c["y_red_safe"] = ysafe
                    c["y_corr"] = 1 if tr["final_answer_correct"] else 0

                labeled_traces.append(
                    {
                        "sample_id": tr["sample_id"],
                        "root_id": tr["root_id"],
                        "dataset": tr["dataset"],
                        "level": tr["level"],
                        "trace_idx": tr["trace_idx"],
                        "has_end_tag": tr["has_end_tag"],
                        "thinking_tokens": tr["thinking_tokens"],
                        "answer_tokens": tr["answer_tokens"],
                        "reference_answer": tr["reference_answer"],
                        "final_answer": tr["final_answer"],
                        "final_answer_correct": tr["final_answer_correct"],
                        "first_converged_idx": conv.first_converged_idx,
                        "first_converged_token": first_tok,
                        "redundant_token_ratio": round(red_ratio, 4),
                        "erroneous_convergence": conv.erroneous_convergence,
                        "checkpoints": ckpts,
                    }
                )

            (out_dir / "checkpoint_labels.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in labeled_traces),
                encoding="utf-8",
            )

    math_traces = [t for t in traces if t["task_type"] == "math"]
    think_lens = [t["thinking_tokens"] for t in math_traces]
    by_ds: dict[str, dict] = {}
    for ds in sorted({t["dataset"] for t in math_traces}):
        sub = [t for t in math_traces if t["dataset"] == ds]
        by_ds[ds] = {
            "traces": len(sub),
            "end_tag_rate": round(sum(1 for t in sub if t["has_end_tag"]) / max(len(sub), 1), 4),
            "parse_rate": round(sum(1 for t in sub if t["final_answer"] is not None) / max(len(sub), 1), 4),
            "accuracy": round(sum(1 for t in sub if t["final_answer_correct"]) / max(len(sub), 1), 4),
            "mean_thinking_tokens": round(sum(t["thinking_tokens"] for t in sub) / max(len(sub), 1), 1),
        }

    # Count questions with mixed (both correct and incorrect) traces for within-question pairing
    by_q: dict[str, set[bool]] = defaultdict(set)
    for t in math_traces:
        by_q[t["sample_id"]].add(bool(t["final_answer_correct"]))
    mixed_q = sum(1 for vals in by_q.values() if len(vals) == 2)

    red_ratios = [x["redundant_token_ratio"] for x in labeled_traces if x["first_converged_token"] is not None]
    err_conv_cnt = sum(1 for x in labeled_traces if x["erroneous_convergence"])
    corr_conv_cnt = sum(
        1 for x in labeled_traces if x["first_converged_token"] is not None and x["final_answer_correct"]
    )
    total_ckpts = sum(len(x["checkpoints"]) for x in labeled_traces)
    pos_red_self = sum(c["y_red_self"] for x in labeled_traces for c in x["checkpoints"])
    pos_red_safe = sum(c["y_red_safe"] for x in labeled_traces for c in x["checkpoints"])

    job_summary = {
        "job_name": job["name"],
        "input_jsonl": job["input_jsonl"],
        "num_questions": len(records),
        "num_samples": job["num_samples"],
        "num_traces": len(traces),
        "rollout_seconds": round(rollout_seconds, 2),
        "probe_seconds": round(probe_seconds, 2),
        "total_generated_tokens": total_gen_tokens,
        "rollout_tokens_per_second": round(total_gen_tokens / max(rollout_seconds, 1e-6), 2),
        "math_summary": {
            "traces": len(math_traces),
            "mixed_correct_incorrect_questions": mixed_q,
            "end_tag_rate": round(sum(1 for t in math_traces if t["has_end_tag"]) / max(len(math_traces), 1), 4),
            "parse_rate": round(sum(1 for t in math_traces if t["final_answer"] is not None) / max(len(math_traces), 1), 4),
            "accuracy": round(sum(1 for t in math_traces if t["final_answer_correct"]) / max(len(math_traces), 1), 4),
            "mean_thinking_tokens": round(statistics.mean(think_lens), 1) if think_lens else 0.0,
            "median_thinking_tokens": round(statistics.median(think_lens), 1) if think_lens else 0.0,
            "max_thinking_tokens": max(think_lens) if think_lens else 0,
            "by_dataset": by_ds,
        },
        "checkpoint_summary": {
            "labeled_traces": len(labeled_traces),
            "total_checkpoints": total_ckpts,
            "y_red_self_positive_rate": round(pos_red_self / max(total_ckpts, 1), 4),
            "y_red_safe_positive_rate": round(pos_red_safe / max(total_ckpts, 1), 4),
            "correct_converged_traces": corr_conv_cnt,
            "erroneous_converged_traces": err_conv_cnt,
            "mean_redundant_token_ratio_when_converged": round(statistics.mean(red_ratios), 4) if red_ratios else 0.0,
        },
    }
    (out_dir / "job_summary.json").write_text(json.dumps(job_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return job_summary


def main() -> None:
    args = parse_args()
    jobs = parse_job_specs(args)
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)

    allowed = (0, 1, 2, 3) if args.allow_any_gpu else (0, 1)
    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=allowed,
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )

    os.environ.setdefault("VLLM_CACHE_ROOT", "/data1/kdy/.cache/vllm")
    os.environ.setdefault("TRITON_CACHE_DIR", "/data1/kdy/.triton/cache")
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    started = datetime.now(timezone.utc).isoformat()
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)

    t_load0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        enable_prefix_caching=True,
        enforce_eager=args.enforce_eager,
        trust_remote_code=False,
    )
    load_seconds = time.perf_counter() - t_load0

    job_results = []
    for job in jobs:
        sub_dir = run_dir if len(jobs) == 1 and job["name"] == "default" else (run_dir / job["name"])
        print(f"=== Running job: {job['name']} ({job['input_jsonl']}, K={job['num_samples']}) ===", flush=True)
        res = run_single_job(llm, tokenizer, job, sub_dir, args, SamplingParams)
        job_results.append(res)
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)

    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "model": args.model,
        "model_family": args.model_family,
        "gpu": gpu_info,
        "load_seconds": round(load_seconds, 2),
        "jobs": job_results,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
