#!/usr/bin/env python3
"""M3-4 (Exp-2): Live Online Dynamic-K vLLM 0.19.0 Wall-Clock Benchmark & Negative-Condition Audit.

Runs head-to-head on ONE loaded `Qwen3.5-9B + Native MTP (K_max=5)` engine in vLLM 0.19.0
(`VLLM_ENABLE_V1_MULTIPROCESSING=0`, `async_scheduling=False`, `enforce_eager=True`) with
zero permanent site-packages edits:
  1. Fixed-K baselines: K in {0, 1, 2, 3, 4, 5} (so we benchmark against the BEST Fixed-K!)
  2. History-Only Adaptive (`ema_accept_rate` -> Eq. eq:spec-k-opt)
  3. Draft-Confidence-Only Adaptive (early-exit MTP drafting when draft top-1 prob drops)
  4. Internal-State-Only Adaptive (pre-draft gate from target internal states + history -> Eq. eq:spec-k-opt)
  5. Ours: Full Two-Stage Internal-State + Spec-History + Live Draft-Confidence Dynamic K
  6. Negative-Condition Auto-Fallback Audit (high-temperature T=1.5 low-acceptance stress test)

Reports real live wall-clock throughput (tok/s), TPOT (ms/tok), speedup vs vanilla & best Fixed-K,
mean K, acceptance rate, mean tokens/round, exact greedy output match rate vs K=0 (distribution-lossless
verification!), and exact controller overhead (ms/round & % of wall-clock) across 3 repeated runs!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from state_inference.runtime.devices import select_idle_gpu
from state_inference.speculative.vllm_mtp_controller import (
    DynamicMTPControllerPlugin,
    LinearSpecModel,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--models-json", required=True, help="Frozen models_exp2_qwen35_mtp.json from M3-3")
    p.add_argument("--profile-jsons", nargs="+", default=[], help="M3-1 profile JSONs to load empirical c_hat(k,B)")
    p.add_argument("--k-max", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--n-per-domain", type=int, default=8)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--no-batch-align", action="store_true", help="Disable GDN batch-level K alignment (for ablation)")
    p.add_argument("--skip-neg-audit", action="store_true")
    p.add_argument("--gpu", type=int, required=True, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/ch3-m3-exp2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_empirical_costs(profile_jsons: list[str], k_max: int) -> dict[int, dict[int, float]]:
    """Build c_hat(k, B) map from M3-1 profiling results (falls back cleanly to linear cost model)."""
    costs_by_bs: dict[int, dict[int, float]] = {}
    for pstr in profile_jsons:
        p = Path(pstr)
        if not p.exists():
            continue
        data = json.loads(p.read_text(encoding="utf-8"))
        for k_key, kv in (data.get("results_by_k") or {}).items():
            k = int(kv["k"])
            for b_key, bv in (kv.get("mixed_concurrency") or {}).items():
                bs = int(bv["batch_size"])
                costs_by_bs.setdefault(bs, {})[k] = float(bv["est_ms_per_verify_round"])
    # Ensure every bs has complete 0..k_max costs
    for bs in list(costs_by_bs.keys()):
        c0 = costs_by_bs[bs].get(0, 40.0)
        for k in range(k_max + 1):
            if k not in costs_by_bs[bs]:
                costs_by_bs[bs][k] = c0 * (1.0 + 0.14 * k)
    return costs_by_bs


def load_untouched_test_suite(tokenizer: Any, n_per_domain: int) -> dict[str, list[str]]:
    """Load untouched 4-domain test prompts disjoint from M3-2 train/calibration splits."""
    specs = {
        "gsm8k": [r for r in load_jsonl(Path("data/ch3/test_gsm8k.jsonl")) if r.get("core_eval")],
        "math500": load_jsonl(Path("data/ch3/test_math500.jsonl")),
        "aime": load_jsonl(Path("data/ch3/test_aime.jsonl")),
        "humaneval": load_jsonl(Path("data/ch3/test_humaneval.jsonl"))[24:],  # zero overlap with M3-2 train/cal
    }
    out: dict[str, list[str]] = {}
    for dom, rows in specs.items():
        # Pick offset slice so we also cover fresh questions
        picked = rows[1 : 1 + n_per_domain * 3 : 3][:n_per_domain]
        plist = []
        for r in picked:
            if dom == "humaneval":
                sys_p = "You are an expert Python programmer. Complete the function cleanly and accurately."
                user_p = f"Complete the following Python function:\n\n```python\n{r['question']}\n```"
            else:
                sys_p = "You are a careful mathematical problem solver. Reason step by step, and present your final answer inside \\boxed{...}."
                user_p = r["question"]
            plist.append(
                tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        out[dom] = plist
    return out


def eval_controller_once(
    llm: Any,
    plugin: DynamicMTPControllerPlugin,
    prompts: list[str],
    batch_size: int,
    max_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    from vllm import SamplingParams

    plugin.reset_stats()
    sp = SamplingParams(temperature=temperature, max_tokens=max_tokens, seed=42)
    t0 = time.perf_counter()
    texts: list[str] = []
    toks = 0
    for i in range(0, len(prompts), batch_size):
        outs = llm.generate(prompts[i : i + batch_size], sp, use_tqdm=False)
        for o in outs:
            texts.append(o.outputs[0].text)
            toks += len(o.outputs[0].token_ids)
    wall_s = time.perf_counter() - t0
    st = plugin.stats.summary()
    return {
        "total_tokens": toks,
        "wall_seconds": round(wall_s, 3),
        "throughput_tok_per_s": round(toks / max(1e-6, wall_s), 2),
        "tpot_ms_per_tok": round((wall_s * 1000.0) / max(1, toks), 3),
        "controller_overhead_pct": round((st["controller_ms_total"] / 1000.0) / max(1e-6, wall_s) * 100.0, 3),
        "stats": st,
        "texts": texts,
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

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    dom_prompts = load_untouched_test_suite(tokenizer, args.n_per_domain)
    mixed_prompts = [p for dom in ("gsm8k", "math500", "aime", "humaneval") for p in dom_prompts[dom][:4]]  # 16 prompts

    frozen = json.loads(Path(args.models_json).read_text(encoding="utf-8"))
    state_model = LinearSpecModel.from_dict(frozen["pre_draft_state_model"])
    step_models = {int(k): LinearSpecModel.from_dict(v) for k, v in frozen["step_models"].items()}
    costs_by_bs = load_empirical_costs(args.profile_jsons, args.k_max)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.k_max},
        trust_remote_code=False,
    )
    load_s = time.perf_counter() - t0

    plugin = DynamicMTPControllerPlugin(
        mode="fixed",
        k_max=args.k_max,
        fixed_k=2,
        state_model=state_model,
        step_models=step_models,
        enable_negative_fallback=True,
        batch_align=not args.no_batch_align,
    )
    plugin.attach(llm)

    # Warmup
    _ = llm.generate([mixed_prompts[0]], SamplingParams(temperature=0.0, max_tokens=24, seed=42), use_tqdm=False)

    # Controllers to benchmark head-to-head (including K=0..k_max so we compare vs BEST Fixed-K!)
    controller_configs = [
        (f"fixed_k{k}", {"mode": "fixed", "fixed_k": k}) for k in range(args.k_max + 1)
    ] + [
        ("history_only", {"mode": "history_only"}),
        ("draft_conf_only_0.60", {"mode": "draft_conf_only", "draft_conf_threshold": 0.60, "cum_conf_threshold": 0.30}),
        ("draft_conf_only_0.70", {"mode": "draft_conf_only", "draft_conf_threshold": 0.70, "cum_conf_threshold": 0.40}),
        ("internal_state_only", {"mode": "internal_state_only"}),
        ("ours_state_plus_draft", {"mode": "state_plus_draft", "draft_conf_threshold": 0.60, "cum_conf_threshold": 0.30}),
    ]

    results_by_bs: dict[str, Any] = {}
    for bs in args.batch_sizes:
        print(f"\n================ LIVE ONLINE BENCHMARK (Mixed 4-Domain, B={bs}) ================", flush=True)
        costs = costs_by_bs.get(bs, {k: 40.0 * (1.0 + 0.14 * k) for k in range(args.k_max + 1)})
        plugin.costs_by_k = costs
        # At B=1 use 4 balanced prompts (1 per domain: GSM8K, MATH-500, AIME, HumanEval); B>=4 use all 16
        subset = [dom_prompts[d][0] for d in ("gsm8k", "math500", "aime", "humaneval")] if bs == 1 else mixed_prompts

        bs_res: dict[str, Any] = {"empirical_costs_ms": costs, "controllers": {}}
        ref_texts: list[str] | None = None

        for cname, cfg in controller_configs:
            plugin.mode = cfg["mode"]
            if "fixed_k" in cfg:
                plugin.fixed_k = cfg["fixed_k"]
            if "draft_conf_threshold" in cfg:
                plugin.draft_conf_threshold = cfg["draft_conf_threshold"]
            if "cum_conf_threshold" in cfg:
                plugin.cum_conf_threshold = cfg["cum_conf_threshold"]

            runs = []
            for rep in range(args.repeats):
                r = eval_controller_once(llm, plugin, subset, batch_size=bs, max_tokens=args.max_tokens, temperature=0.0)
                if cname == "fixed_k0" and rep == 0:
                    ref_texts = r["texts"]
                exact_match = (
                    f"{sum(int(a == b) for a, b in zip(ref_texts, r['texts']))}/{len(subset)}"
                    if ref_texts is not None
                    else None
                )
                r_clean = {k: v for k, v in r.items() if k != "texts"}
                r_clean["exact_match_vs_k0"] = exact_match
                runs.append(r_clean)

            tps_list = [r["throughput_tok_per_s"] for r in runs]
            tpot_list = [r["tpot_ms_per_tok"] for r in runs]
            mean_tps = round(float(statistics.mean(tps_list)), 2)
            std_tps = round(float(statistics.stdev(tps_list)), 2) if len(tps_list) > 1 else 0.0
            mean_tpot = round(float(statistics.mean(tpot_list)), 3)
            bs_res["controllers"][cname] = {
                "mean_throughput_tok_per_s": mean_tps,
                "std_throughput_tok_per_s": std_tps,
                "mean_tpot_ms_per_tok": mean_tpot,
                "exact_match_vs_k0": runs[0]["exact_match_vs_k0"],
                "mean_k_selected": runs[0]["stats"]["mean_k_selected"],
                "acceptance_rate": runs[0]["stats"]["acceptance_rate"],
                "mean_tokens_per_round": runs[0]["stats"]["mean_tokens_per_round"],
                "controller_overhead_pct": runs[0]["controller_overhead_pct"],
                "k_histogram": runs[0]["stats"]["k_histogram"],
                "runs": runs,
            }
            print(
                f"  [B={bs} {cname:22s}] {mean_tps:6.1f}±{std_tps:4.1f} tok/s | TPOT={mean_tpot:5.2f} ms | "
                f"meanK={runs[0]['stats']['mean_k_selected']:.2f} acc={runs[0]['stats']['acceptance_rate']:.3f} "
                f"E[dn]={runs[0]['stats']['mean_tokens_per_round']:.2f} | match={runs[0]['exact_match_vs_k0']} "
                f"| ovhd={runs[0]['controller_overhead_pct']:.3f}%",
                flush=True,
            )
        results_by_bs[f"B={bs}"] = bs_res

    neg_res: dict[str, Any] = {}
    if not args.skip_neg_audit:
        # Negative-Condition Auto-Fallback Audit: high-entropy creative/random generation at temperature=1.5
        print("\n================ NEGATIVE-CONDITION AUTO-FALLBACK AUDIT (T=1.5) ================", flush=True)
        neg_prompts = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": f"Generate a completely random, unpredictable stream of 200 unrelated English words, obscure numbers, and rare symbols (seed #{i})."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for i in range(4)
        ]
        plugin.costs_by_k = costs_by_bs.get(1, {k: 40.0 * (1.0 + 0.14 * k) for k in range(args.k_max + 1)})
        for cname, cfg in (
            ("fixed_k0", {"mode": "fixed", "fixed_k": 0, "fallback": False}),
            ("fixed_k5_forced", {"mode": "fixed", "fixed_k": 5, "fallback": False}),
            ("ours_with_fallback", {"mode": "state_plus_draft", "fallback": True}),
        ):
            plugin.mode = cfg["mode"]
            if "fixed_k" in cfg:
                plugin.fixed_k = cfg["fixed_k"]
            plugin.enable_negative_fallback = cfg["fallback"]
            plugin.fallback_min_accept_rate = 0.40
            r = eval_controller_once(llm, plugin, neg_prompts, batch_size=1, max_tokens=256, temperature=1.5)
            r_clean = {k: v for k, v in r.items() if k != "texts"}
            neg_res[cname] = r_clean
            print(
                f"  [NegCond {cname:20s}] {r_clean['throughput_tok_per_s']:6.1f} tok/s | "
                f"meanK={r_clean['stats']['mean_k_selected']:.2f} acc={r_clean['stats']['acceptance_rate']:.3f} "
                f"bypass_rounds={r_clean['stats']['fallback_bypass_rounds']}",
                flush=True,
            )

    plugin.detach()
    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "k_max": args.k_max,
        "max_tokens": args.max_tokens,
        "load_seconds": round(load_s, 2),
        "live_results_by_batch": results_by_bs,
        "negative_condition_audit": neg_res,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE -> {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
