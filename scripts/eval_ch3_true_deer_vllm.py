#!/usr/bin/env python3
"""M2.5 Batch 2B (CH3-P0-03): Faithful DEER Baseline with Real Trial-Answer Confidence & Cost.

Implements the core mechanism of DEER (Yang et al., 2025, "Dynamic Early Exit in Reasoning Models"):
  1. Detects reflection-transition anchors ("Wait", "Alternatively", "Let me double-check", "Hold on",
     "Let's verify") strictly causally via exact tokenizer token-ID prefixes (NO future leakage).
  2. At each triggered checkpoint, injects `\n</think>\nTherefore, the final answer is \boxed{` and
     runs real vLLM greedy trial decoding WITH `logprobs=1` to obtain:
       - exact trial answer string & correctness;
       - exact geometric-mean token probability `conf_deer = exp(mean(log p_i))` over answer tokens;
       - exact trial generation token count (counted as real extra compute overhead whenever rejected!).
  3. Sweeps the FULL DEER confidence threshold curve (`tau in [0.50 .. 0.99]`) with root-level
     cluster bootstrap 95% CIs and total token accounting (thinking + final answer + rejected trials).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.checkpoints import compute_causal_checkpoint_mask_from_token_ids
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags, extract_math_answer


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--rollout-base", required=True)
    p.add_argument("--splits", nargs="+", default=["test_gsm8k", "test_math500", "test_aime"])
    p.add_argument("--gpu", type=int, default=3, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--min-thinking-tokens", type=int, default=256)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def extract_boxed_prefix_and_len(text: str) -> tuple[str | None, int]:
    depth = 1
    for i, ch in enumerate(text):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                cand = text[:i].strip()
                return (cand if cand else None), i
    return extract_math_answer(text), len(text)


def root_ci(roots_list: list[str], corrs: list[int], n_boot: int = 1000, seed: int = 42) -> list[float]:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots_list):
        by_root[rt].append(i)
    roots = sorted(by_root.keys())
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        vals.append(sum(corrs[i] for i in idxs) / len(idxs))
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]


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
    decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)
    start_tag, end_tag = default_thinking_tags(args.model_family)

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

    sp_trial = SamplingParams(
        temperature=0.0,
        max_tokens=24,
        logprobs=1,
        stop=["\n", "<|im_end|>"],
        seed=42,
    )

    rbase = Path(args.rollout_base)
    results_by_split: dict[str, Any] = {}

    for split in args.splits:
        labels = load_jsonl(rbase / split / "checkpoint_labels.jsonl")
        traces = load_jsonl(rbase / split / "traces.jsonl")
        tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}

        trial_prompts: list[str] = []
        trial_meta: list[tuple[int, int]] = []  # (trace_i, ckpt_i)
        trace_records = []

        for t_i, lb in enumerate(labels):
            tr = tmap[(lb["sample_id"], int(lb["trace_idx"]))]
            think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
            ckpts = lb.get("checkpoints") or []
            positions = [int(c["thinking_token_pos"]) for c in ckpts]
            # Strictly causal reflection-anchor trigger (NO future leakage!)
            refl_mask = compute_causal_checkpoint_mask_from_token_ids(
                think_ids, positions, decode_fn, "reflection_anchor", min_tokens=24
            )
            prompt_prefix = tr["prompt_text"]
            if not tr.get("prompt_started_thinking"):
                prompt_prefix = prompt_prefix + f"{start_tag}\n"

            ckpt_entries = []
            for c_i, (c, is_refl) in enumerate(zip(ckpts, refl_mask)):
                pos = int(c["thinking_token_pos"])
                entry = {
                    "pos": pos,
                    "is_refl": is_refl,
                    "orig_ckpt_correct": int(answers_equivalent(c.get("probe_answer"), lb.get("reference_answer"))),
                    "trial_conf": None,
                    "trial_correct": None,
                    "trial_tokens": 0,
                }
                ckpt_entries.append(entry)
                if is_refl and pos >= args.min_thinking_tokens:
                    prefix_text = decode_fn(think_ids[:pos])
                    p_str = f"{prompt_prefix}{prefix_text}\n{end_tag}\nTherefore, the final answer is \\boxed{{"
                    trial_prompts.append(p_str)
                    trial_meta.append((t_i, c_i))

            if lb.get("has_end_tag"):
                ref_corr = int(bool(lb.get("final_answer_correct")))
                ref_think = int(lb["thinking_tokens"])
                ref_ans = int(lb.get("answer_tokens", 0))
            elif ckpt_entries:
                ref_corr = ckpt_entries[-1]["orig_ckpt_correct"]
                ref_think = ckpt_entries[-1]["pos"]
                ref_ans = 16
            else:
                ref_corr = 0
                ref_think = int(lb["thinking_tokens"])
                ref_ans = 0

            trace_records.append(
                {
                    "sample_id": lb["sample_id"],
                    "root_id": lb["root_id"],
                    "ref_answer": lb.get("reference_answer"),
                    "ref_corr": ref_corr,
                    "ref_think": ref_think,
                    "ref_total": ref_think + ref_ans,
                    "ckpts": ckpt_entries,
                }
            )

        print(f"=== [True DEER] Running {len(trial_prompts)} real logprob trials on {split} ===", flush=True)
        t_gen0 = time.perf_counter()
        outs = llm.generate(trial_prompts, sp_trial)
        trial_wall_s = time.perf_counter() - t_gen0
        ms_per_trial = (trial_wall_s * 1000.0) / max(len(trial_prompts), 1)

        for (t_i, c_i), req_out in zip(trial_meta, outs):
            cand = req_out.outputs[0]
            ans_str, end_char = extract_boxed_prefix_and_len(cand.text)
            # Compute DEER geometric-mean token probability over tokens up to closing brace (or full completion)
            lps = []
            if cand.logprobs:
                char_acc = 0
                for tok_id, lp_dict in zip(cand.token_ids, cand.logprobs):
                    if lp_dict and tok_id in lp_dict:
                        lp_val = lp_dict[tok_id].logprob
                        tok_txt = lp_dict[tok_id].decoded_token or ""
                        lps.append(float(lp_val))
                        char_acc += len(tok_txt)
                        if "}" in tok_txt or char_acc >= end_char:
                            break
            conf = float(math.exp(sum(lps) / len(lps))) if lps else 0.0
            rec = trace_records[t_i]
            rec["ckpts"][c_i]["trial_conf"] = round(conf, 6)
            rec["ckpts"][c_i]["trial_correct"] = int(answers_equivalent(ans_str, rec["ref_answer"]))
            rec["ckpts"][c_i]["trial_tokens"] = len(cand.token_ids) + 8  # include close tag + prompt overhead

        # Sweep full DEER threshold curve
        roots_list = [r["root_id"] for r in trace_records]
        full_think_mean = float(np.mean([r["ref_think"] for r in trace_records]))
        full_total_mean = float(np.mean([r["ref_total"] for r in trace_records]))
        sweep = {}
        for tau in [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99]:
            corrs, t_toks, tot_toks, trial_calls, extra_trial_toks = [], [], [], [], []
            for r in trace_records:
                stopped = None
                n_trials = 0
                rej_toks = 0
                for c in r["ckpts"]:
                    if c["trial_conf"] is None:
                        continue
                    n_trials += 1
                    if c["trial_conf"] >= tau:
                        stopped = c
                        break
                    else:
                        rej_toks += c["trial_tokens"]
                if stopped is not None:
                    corrs.append(stopped["trial_correct"])
                    t_toks.append(stopped["pos"])
                    tot_toks.append(stopped["pos"] + stopped["trial_tokens"] + rej_toks)
                else:
                    corrs.append(r["ref_corr"])
                    t_toks.append(r["ref_think"])
                    tot_toks.append(r["ref_total"] + rej_toks)
                trial_calls.append(n_trials)
                extra_trial_toks.append(rej_toks)

            mt = float(np.mean(t_toks))
            mtot = float(np.mean(tot_toks))
            mc = float(np.mean(trial_calls))
            sweep[f"tau={tau}"] = {
                "acc_point": round(float(np.mean(corrs)), 4),
                "acc_root_95ci": root_ci(roots_list, corrs),
                "mean_thinking_tokens": round(mt, 1),
                "thinking_saving_pct": round((1.0 - mt / full_think_mean) * 100.0, 2),
                "mean_total_tokens_incl_trials": round(mtot, 1),
                "total_token_saving_pct": round((1.0 - mtot / full_total_mean) * 100.0, 2),
                "mean_trial_calls": round(mc, 2),
                "mean_rejected_trial_tokens": round(float(np.mean(extra_trial_toks)), 1),
                "est_trial_overhead_ms": round(mc * ms_per_trial, 1),
            }

        results_by_split[split] = {
            "n_traces": len(trace_records),
            "total_trials_executed": len(trial_prompts),
            "trial_wall_seconds": round(trial_wall_s, 2),
            "mean_ms_per_trial_batched": round(ms_per_trial, 2),
            "full_budget_ref_acc": round(float(np.mean([r["ref_corr"] for r in trace_records])), 4),
            "full_budget_ref_total_tokens": round(full_total_mean, 1),
            "deer_threshold_curve": sweep,
        }

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "load_seconds": round(load_s, 2),
        "splits": results_by_split,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for sp, d in results_by_split.items():
        print(f"\n=== TRUE DEER [{sp}] (ref={d['full_budget_ref_acc']*100:.1f}%, tot={d['full_budget_ref_total_tokens']}, trials={d['total_trials_executed']}) ===")
        for k, m in d["deer_threshold_curve"].items():
            print(
                f"  {k:9s} acc={m['acc_point']*100:5.1f}% CI={[round(x*100,1) for x in m['acc_root_95ci']]} "
                f"think={m['mean_thinking_tokens']:6.1f} tot_incl_trials={m['mean_total_tokens_incl_trials']:6.1f} "
                f"tot_save={m['total_token_saving_pct']:5.1f}% trials={m['mean_trial_calls']:4.2f}"
            )


if __name__ == "__main__":
    main()
