#!/usr/bin/env python3
"""M3-1 (Exp-2): Comprehensive Qwen3.5-9B + Native MTP Profiling across K, Domains, and Concurrency.

Measures on real vLLM 0.19.0 (Qwen3.5-9B BF16 with native mtp_num_hidden_layers=1):
  1. Domain x K grid: K in {0 (vanilla), 1, 2, 3, 4, 5} across 4 diverse domains
     (GSM8K easy math, MATH-500 medium/hard math, AIME competition math, HumanEval Python code;
     16 untouched test prompts per domain = 64 prompts total) at B=1 (single-request TPOT)
     and batched B=8 (multi-request throughput).
  2. Concurrency scaling & Negative-Condition Boundary: B in {1, 4, 8, 16} across K in {0, 1, 2, 3, 4, 5}
     on mixed math+code workload to measure empirical step cost c_hat(k, B) and find exact
     compute-bound crossover points where K > 0 stops helping or turns negative.
  3. Exact vLLM V1 SpecDecodingStats (num_drafts, mean accepted tokens E[Delta n], per-position
     acceptance rates alpha_1..alpha_K) and exact greedy output match rate vs vanilla K=0.

Runs cleanly on a single assigned GPU (--gpu 2 or 3) and supports sharding K values across
GPU 2 and GPU 3 in parallel!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

from state_inference.runtime.devices import select_idle_gpu


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--k-values", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--domains", nargs="+", default=["gsm8k", "math500", "aime", "humaneval"])
    p.add_argument("--n-per-domain", type=int, default=12)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16])
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--enforce-eager", action="store_true", default=True)
    p.add_argument("--gpu", type=int, required=True, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/ch3-m3-exp2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_domain_prompts(tokenizer: Any, domains: list[str], n_per_domain: int) -> dict[str, list[dict]]:
    """Load untouched prompts from data/ch3/*.jsonl across 4 distinct domains."""
    domain_files = {
        "gsm8k": ("data/ch3/test_gsm8k.jsonl", True),
        "math500": ("data/ch3/test_math500.jsonl", False),
        "aime": ("data/ch3/test_aime.jsonl", False),
        "humaneval": ("data/ch3/test_humaneval.jsonl", False),
    }
    out: dict[str, list[dict]] = {}
    for dom in domains:
        fpath, core_only = domain_files[dom]
        rows = load_jsonl(Path(fpath))
        if core_only:
            rows = [r for r in rows if r.get("core_eval")]
        step = max(1, len(rows) // n_per_domain)
        picked = rows[::step][:n_per_domain]
        items = []
        for r in picked:
            if dom == "humaneval":
                sys_p = "You are an expert Python programmer. Complete the function cleanly and accurately."
                user_p = f"Complete the following Python function:\n\n```python\n{r['question']}\n```"
            else:
                sys_p = "You are a careful mathematical problem solver. Reason step by step, and present your final answer inside \\boxed{...}."
                user_p = r["question"]
            prompt = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            items.append({"sample_id": r["sample_id"], "domain": dom, "prompt": prompt})
        out[dom] = items
    return out


def extract_spec_metrics(llm: Any) -> dict[str, Any] | None:
    """Read cumulative vLLM V1 SpecDecodingStats from Prometheus/metrics if available."""
    try:
        from prometheus_client import REGISTRY

        snap: dict[str, Any] = {}
        per_pos: dict[int, float] = {}
        for metric in REGISTRY.collect():
            if "spec_decode" not in metric.name:
                continue
            for s in metric.samples:
                if s.name.endswith("_total") or s.name.endswith("_count") or s.name.endswith("_sum"):
                    if "position" in s.labels:
                        per_pos[int(s.labels["position"])] = float(s.value)
                    else:
                        snap[s.name] = float(s.value)
        if per_pos:
            snap["accepted_per_pos"] = [per_pos[i] for i in sorted(per_pos.keys())]
        return snap if snap else None
    except Exception:
        return None


def diff_spec_metrics(before: dict[str, Any] | None, after: dict[str, Any] | None, k: int) -> dict[str, Any]:
    if not after or k <= 0:
        return {}
    b = before or {}

    def _d(key: str) -> float:
        for cand in (key, f"vllm:{key}"):
            if cand in after:
                return max(0.0, float(after[cand]) - float(b.get(cand, 0.0)))
        return 0.0

    drafts = _d("spec_decode_num_drafts_total")
    draft_toks = _d("spec_decode_num_draft_tokens_total")
    acc_toks = _d("spec_decode_num_accepted_tokens_total")
    pos_after = after.get("accepted_per_pos") or []
    pos_before = b.get("accepted_per_pos") or [0.0] * len(pos_after)
    pos_deltas = [max(0.0, pos_after[i] - (pos_before[i] if i < len(pos_before) else 0.0)) for i in range(len(pos_after))]
    pos_rates = [round(v / max(1.0, drafts), 4) for v in pos_deltas] if drafts > 0 else []
    mean_acc_len = (acc_toks / drafts + 1.0) if drafts > 0 else 1.0
    acc_rate = (acc_toks / draft_toks) if draft_toks > 0 else 0.0
    return {
        "num_drafts": int(round(drafts)),
        "num_draft_tokens": int(round(draft_toks)),
        "num_accepted_tokens": int(round(acc_toks)),
        "acceptance_rate": round(acc_rate, 4),
        "mean_tokens_per_round": round(mean_acc_len, 4),
        "per_position_accept_rate": pos_rates,
    }


def run_batch_chunks(llm: Any, prompts: list[str], batch_size: int, max_tokens: int, temperature: float, k: int) -> dict[str, Any]:
    from vllm import SamplingParams

    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=42)
    m_before = extract_spec_metrics(llm)
    t0 = time.perf_counter()
    all_texts: list[str] = []
    all_tok_counts: list[int] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        outs = llm.generate(chunk, sp, use_tqdm=False)
        for o in outs:
            all_texts.append(o.outputs[0].text)
            all_tok_counts.append(len(o.outputs[0].token_ids))
    wall_s = time.perf_counter() - t0
    m_after = extract_spec_metrics(llm)

    tot_toks = sum(all_tok_counts)
    spec = diff_spec_metrics(m_before, m_after, k)
    n_rounds = spec.get("num_drafts", 0)
    ms_per_round = round((wall_s * 1000.0) / n_rounds, 3) if n_rounds > 0 else round((wall_s * 1000.0) / max(1, tot_toks), 3)
    return {
        "n_prompts": len(prompts),
        "batch_size": batch_size,
        "total_output_tokens": tot_toks,
        "wall_seconds": round(wall_s, 3),
        "throughput_tok_per_s": round(tot_toks / max(1e-6, wall_s), 2),
        "tpot_ms_per_tok": round((wall_s * 1000.0) / max(1, tot_toks), 3),
        "est_ms_per_verify_round": ms_per_round,
        "spec_stats": spec,
        "texts": all_texts,
    }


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

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    dom_prompts = load_domain_prompts(tokenizer, args.domains, args.n_per_domain)
    mixed_prompts = [item["prompt"] for dom in args.domains for item in dom_prompts[dom][:4]]  # 16 balanced mixed prompts

    results_by_k: dict[str, Any] = {}
    ref_texts_by_dom: dict[str, list[str]] = {}

    for k in args.k_values:
        print(f"\n================ [GPU {args.gpu}] Profiling K={k} ================", flush=True)
        kwargs: dict[str, Any] = {
            "model": args.model,
            "dtype": "bfloat16",
            "max_model_len": 4096,
            "gpu_memory_utilization": args.gpu_mem_util,
            "enforce_eager": args.enforce_eager,
            "enable_prefix_caching": False,
            "disable_log_stats": False,
            "trust_remote_code": False,
        }
        if k > 0:
            kwargs["speculative_config"] = {"method": "mtp", "num_speculative_tokens": k}

        t_load = time.perf_counter()
        llm = LLM(**kwargs)
        load_s = time.perf_counter() - t_load

        # Warmup
        _ = llm.generate([mixed_prompts[0]], SamplingParams(temperature=0.0, max_tokens=32, seed=42), use_tqdm=False)

        # 1. Domain x B=1 (single-request latency & exact domain acceptance profile)
        dom_b1: dict[str, Any] = {}
        dom_b_full: dict[str, Any] = {}
        for dom in args.domains:
            plist = [x["prompt"] for x in dom_prompts[dom]]
            # B=1 on first 6 prompts (fast, clean per-request TPOT)
            r1 = run_batch_chunks(llm, plist[:6], batch_size=1, max_tokens=args.max_tokens, temperature=args.temperature, k=k)
            # Full domain batch (B=n_per_domain, e.g. 12) for domain throughput & acceptance stats
            rb = run_batch_chunks(llm, plist, batch_size=len(plist), max_tokens=args.max_tokens, temperature=args.temperature, k=k)
            if k == 0:
                ref_texts_by_dom[dom] = rb["texts"]
            elif dom in ref_texts_by_dom:
                rb["exact_match_vs_k0"] = f"{sum(int(a == b) for a, b in zip(ref_texts_by_dom[dom], rb['texts']))}/{len(plist)}"
            dom_b1[dom] = {kk: vv for kk, vv in r1.items() if kk != "texts"}
            dom_b_full[dom] = {kk: vv for kk, vv in rb.items() if kk != "texts"}
            print(
                f"  [K={k} {dom:10s}] B=1: {r1['throughput_tok_per_s']:6.1f} tok/s ({r1['tpot_ms_per_tok']:5.2f} ms/tok) "
                f"| B={len(plist)}: {rb['throughput_tok_per_s']:6.1f} tok/s | spec={rb['spec_stats']}",
                flush=True,
            )

        # 2. Concurrency scaling on 16 mixed prompts (B in {1, 4, 8, 16})
        conc_res: dict[str, Any] = {}
        for bs in args.batch_sizes:
            subset = mixed_prompts[:8] if bs == 1 else mixed_prompts
            rc = run_batch_chunks(llm, subset, batch_size=bs, max_tokens=args.max_tokens, temperature=args.temperature, k=k)
            conc_res[f"B={bs}"] = {kk: vv for kk, vv in rc.items() if kk != "texts"}
            print(
                f"  [K={k} Mixed B={bs:2d}] {rc['throughput_tok_per_s']:6.1f} tok/s | "
                f"TPOT={rc['tpot_ms_per_tok']:5.2f} ms/tok | round={rc['est_ms_per_verify_round']:5.2f} ms | "
                f"E[dn]={rc['spec_stats'].get('mean_tokens_per_round', 1.0)}",
                flush=True,
            )

        results_by_k[f"K={k}"] = {
            "k": k,
            "load_seconds": round(load_s, 2),
            "domain_b1": dom_b1,
            "domain_batched": dom_b_full,
            "mixed_concurrency": conc_res,
        }

        del llm
        gc.collect()
        torch.cuda.empty_cache()

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "k_values": args.k_values,
        "domains": args.domains,
        "n_per_domain": args.n_per_domain,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "enforce_eager": args.enforce_eager,
        "results_by_k": results_by_k,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE -> {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
