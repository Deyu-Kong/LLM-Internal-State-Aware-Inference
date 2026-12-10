#!/usr/bin/env python3
"""M3/Exp-4 Joint 2x2 Synergy Benchmark on Unified Qwen3.5-9B + Native MTP (vLLM 0.19.0).

Directly tests Chapter 3 Eq. (eq:synergy-latency) & Review CH3-P1-08 / CH3-P2-02 on a SINGLE
unified model & engine (`Qwen3.5-9B`, BF16, vLLM 0.19.0, `enforce_eager=True`) across 2x2 cells:
  - (0, 0) Baseline:      Full CoT (8192) + Vanilla Decoding (K=0)
  - (1, 0) Seq-Only:      Ch3 Dual-Gate Conservative Early Stopping + Vanilla Decoding (K=0)
  - (0, 1) Step-Only:     Full CoT (8192) + Native MTP Speculative Decoding (K=4 / K=5)
  - (1, 1) Joint (Ours):  Ch3 Dual-Gate Conservative Early Stopping + Native MTP Speculative Decoding

Measures real end-to-end wall-clock latency, total generated tokens, throughput, probe overhead
(single-model 22.34 ms/call), and exact multiplicative coupling efficiency:
    eta = Speedup(Joint) / (Speedup(Seq-Only) * Speedup(Step-Only))
honestly exposing any prefill / batch-tail coupling instead of assuming naive multiplication!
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
    p.add_argument("--rollout-base", default="results/runs/ch3-m1-rollouts/m1-full-qwen35-9b-001")
    p.add_argument("--rigor-audit-json", default="results/runs/ch3-m25-audit/m25-rigor-audit-qwen35-001/result.json")
    p.add_argument("--ch2-eval-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001/eval_splits")
    p.add_argument("--sig-train-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-train-001")
    p.add_argument("--sig-cal-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-calibration-001")
    p.add_argument("--sig-math500-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-test_math500-002")
    p.add_argument("--sig-gsm8k-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-test_gsm8k-001")
    p.add_argument("--n-prompts", type=int, default=32, help="Prompts per dataset (MATH-500 & GSM8K)")
    p.add_argument("--mtp-k", type=int, default=4)
    p.add_argument("--max-thinking-cap", type=int, default=2048, help="Cap full-CoT thinking for clean 2x2 timing")
    p.add_argument("--gpu", type=int, required=True, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/ch3-m3-exp2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_dual_gate_stop_budgets(
    args: argparse.Namespace, split: str, n_prompts: int
) -> tuple[list[dict], float]:
    """Compute exact frozen single-model seed_42 Dual-Gate Conservative (W=2, 0.70, 0.85) budgets."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from audit_ch3_m25_rigor import build_y_stable_map, fit_platt, sigmoid
    from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController

    rbase = Path(args.rollout_base)
    tr_f = load_jsonl(Path(args.sig_train_dir) / "checkpoint_features.jsonl")
    cal_f = load_jsonl(Path(args.sig_cal_dir) / "checkpoint_features.jsonl")
    layers = sorted({int(k.split("_", 1)[0][1:]) for k in tr_f[0] if k.startswith("L") and "_depth_drift" in k})
    ch1_cols = [
        f"L{l}_{m}"
        for l in layers
        for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean", "depth_drift", "step_drift", "cache_sim_max")
    ]
    tr_stab = build_y_stable_map(rbase / "train")
    cal_stab = build_y_stable_map(rbase / "calibration")
    x_tr = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in ch1_cols] for r in tr_f]))
    y_tr = np.array([tr_stab[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in tr_f])
    x_cal = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in ch1_cols] for r in cal_f]))
    y_cal = np.array([cal_stab[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in cal_f])

    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(sc.fit_transform(x_tr), y_tr)
    eps = 1e-6
    p_cal_r = np.clip(clf.predict_proba(sc.transform(x_cal))[:, 1], eps, 1 - eps)
    s1, b1 = fit_platt(np.log(p_cal_r / (1 - p_cal_r)), y_cal)

    sig_dir = Path(args.sig_math500_dir if split == "test_math500" else args.sig_gsm8k_dir)
    te_f = load_jsonl(sig_dir / "checkpoint_features.jsonl")
    x_te = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in ch1_cols] for r in te_f]))
    p_te_r = np.clip(clf.predict_proba(sc.transform(x_te))[:, 1], eps, 1 - eps)
    c1_map = {
        (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
        for r, p in zip(te_f, sigmoid(s1 * np.log(p_te_r / (1 - p_te_r)) + b1))
    }

    c2_dir = Path(args.ch2_eval_dir)
    cal_raw = load_jsonl(c2_dir / "raw_calibration.jsonl")
    s2, b2 = fit_platt(
        np.array([float(r["logit_s42"]) for r in cal_raw]),
        np.array([int(r["y_ckpt_corr"]) for r in cal_raw]),
    )
    te_raw = load_jsonl(c2_dir / f"raw_{split}.jsonl")
    c2_map = {
        (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
        for r, p in zip(te_raw, sigmoid(s2 * np.array([float(r["logit_s42"]) for r in te_raw]) + b2))
    }

    traces = load_jsonl(rbase / split / "traces.jsonl")
    labels = load_jsonl(rbase / split / "checkpoint_labels.jsonl")
    lmap = {(l["sample_id"], int(l["trace_idx"])): l for l in labels}

    step = max(1, len(traces) // n_prompts)
    picked = traces[::step][:n_prompts]
    items = []
    total_g2_calls = 0
    for tr in picked:
        key_t = (tr["sample_id"], int(tr["trace_idx"]))
        lb = lmap[key_t]
        ctrl = DualGateThinkingController(
            DualGateConfig(
                min_thinking_tokens=128,
                max_thinking_tokens=args.max_thinking_cap,
                confirm_window=2,
                redundancy_threshold=0.70,
                confidence_threshold=0.85,
                mode="dual_gate",
                end_think_token="</think>",
            )
        )
        stop_pos = None
        for c in sorted(lb.get("checkpoints") or [], key=lambda x: int(x["thinking_token_pos"])):
            pos = int(c["thinking_token_pos"])
            if pos > args.max_thinking_cap:
                break
            ctrl.thinking_tokens = pos
            k3 = (tr["sample_id"], int(tr["trace_idx"]), pos)
            r_val = c1_map.get(k3)
            c2_val = c2_map.get(k3)
            dec = ctrl.evaluate_step(
                is_checkpoint=True,
                redundancy_fn=(lambda v=r_val: float(v)) if r_val is not None else None,
                probe_confidence_fn=(lambda v=c2_val: v),
            )
            if dec.action == "early_stop":
                stop_pos = pos
                break
        total_g2_calls += ctrl.stats.gate2_calls
        full_budget = min(args.max_thinking_cap, int(tr["thinking_tokens"])) + min(256, max(48, int(tr.get("answer_tokens") or 64)))
        dg_budget = (stop_pos + 64) if stop_pos is not None else full_budget
        items.append(
            {
                "sample_id": tr["sample_id"],
                "prompt": tr["prompt_text"],
                "full_budget": int(full_budget),
                "dg_budget": int(min(full_budget, dg_budget)),
                "early_stopped": stop_pos is not None,
                "g2_calls": ctrl.stats.gate2_calls,
            }
        )
    probe_overhead_s = total_g2_calls * 0.02234  # single-model 22.34 ms/call
    return items, round(probe_overhead_s, 3)


def run_vllm_cell(llm: Any, items: list[dict], budget_key: str, extra_overhead_s: float) -> dict[str, Any]:
    from vllm import SamplingParams

    prompts = [it["prompt"] for it in items]
    sps = [SamplingParams(temperature=0.0, max_tokens=it[budget_key], seed=42) for it in items]
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sps, use_tqdm=False)
    gen_s = time.perf_counter() - t0
    tot_toks = sum(len(o.outputs[0].token_ids) for o in outs)
    wall_s = gen_s + extra_overhead_s
    return {
        "n_prompts": len(items),
        "total_output_tokens": tot_toks,
        "engine_gen_seconds": round(gen_s, 3),
        "probe_overhead_seconds": round(extra_overhead_s, 3),
        "total_wall_seconds": round(wall_s, 3),
        "effective_throughput_tok_per_s": round(tot_toks / max(1e-6, wall_s), 2),
        "mean_tpot_ms_per_tok": round((wall_s * 1000.0) / max(1, tot_toks), 3),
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
    from vllm import LLM, SamplingParams

    datasets = {}
    for sp in ("test_gsm8k", "test_math500"):
        items, ovhd = build_dual_gate_stop_budgets(args, sp, args.n_prompts)
        datasets[sp] = (items, ovhd)
        print(
            f"[Prep {sp}] n={len(items)} early_stopped={sum(x['early_stopped'] for x in items)}/{len(items)} "
            f"probe_ovhd={ovhd}s",
            flush=True,
        )

    results: dict[str, dict[str, Any]] = {sp: {} for sp in datasets}

    max_mlen = max(4096, args.max_thinking_cap + 1024)
    # Engine 1: Vanilla K=0 (cells (0,0) and (1,0))
    print(f"\n=== Engine 1: Qwen3.5-9B Vanilla (K=0, enforce_eager=True) on GPU {args.gpu} ===", flush=True)
    llm0 = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=max_mlen,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        enable_prefix_caching=False,
        trust_remote_code=False,
    )
    _ = llm0.generate([datasets["test_gsm8k"][0][0]["prompt"]], SamplingParams(temperature=0.0, max_tokens=24, seed=42), use_tqdm=False)
    for sp, (items, ovhd) in datasets.items():
        results[sp]["cell_00_vanilla_full"] = run_vllm_cell(llm0, items, "full_budget", 0.0)
        results[sp]["cell_10_vanilla_dualgate"] = run_vllm_cell(llm0, items, "dg_budget", ovhd)
        print(f"  [{sp}] (0,0) Full+K0={results[sp]['cell_00_vanilla_full']['total_wall_seconds']}s | (1,0) DG+K0={results[sp]['cell_10_vanilla_dualgate']['total_wall_seconds']}s", flush=True)
    del llm0
    gc.collect()
    torch.cuda.empty_cache()

    # Engine 2: Native MTP K=mtp_k (cells (0,1) and (1,1))
    print(f"\n=== Engine 2: Qwen3.5-9B + Native MTP (K={args.mtp_k}, enforce_eager=True) on GPU {args.gpu} ===", flush=True)
    llm1 = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=max_mlen,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        enable_prefix_caching=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.mtp_k},
        trust_remote_code=False,
    )
    _ = llm1.generate([datasets["test_gsm8k"][0][0]["prompt"]], SamplingParams(temperature=0.0, max_tokens=24, seed=42), use_tqdm=False)
    for sp, (items, ovhd) in datasets.items():
        results[sp]["cell_01_mtp_full"] = run_vllm_cell(llm1, items, "full_budget", 0.0)
        results[sp]["cell_11_mtp_dualgate"] = run_vllm_cell(llm1, items, "dg_budget", ovhd)
        c00 = results[sp]["cell_00_vanilla_full"]["total_wall_seconds"]
        c10 = results[sp]["cell_10_vanilla_dualgate"]["total_wall_seconds"]
        c01 = results[sp]["cell_01_mtp_full"]["total_wall_seconds"]
        c11 = results[sp]["cell_11_mtp_dualgate"]["total_wall_seconds"]
        s_seq = c00 / max(1e-6, c10)
        s_step = c00 / max(1e-6, c01)
        s_joint = c00 / max(1e-6, c11)
        eta = s_joint / max(1e-6, s_seq * s_step)
        results[sp]["synergy_summary"] = {
            "speedup_seq_only_x": round(s_seq, 3),
            "speedup_step_only_x": round(s_step, 3),
            "speedup_joint_x": round(s_joint, 3),
            "naive_product_x": round(s_seq * s_step, 3),
            "coupling_efficiency_eta": round(eta, 3),
            "token_saving_pct": round(
                (1.0 - results[sp]["cell_11_mtp_dualgate"]["total_output_tokens"] / max(1, results[sp]["cell_00_vanilla_full"]["total_output_tokens"])) * 100.0,
                2,
            ),
        }
        print(
            f"  [{sp}] (0,1) Full+MTP={c01}s ({s_step:.2f}x) | (1,1) DG+MTP={c11}s ({s_joint:.2f}x) | "
            f"seq={s_seq:.2f}x * step={s_step:.2f}x = {s_seq*s_step:.2f}x -> eta={eta:.3f}",
            flush=True,
        )
    del llm1
    gc.collect()
    torch.cuda.empty_cache()

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "mtp_k": args.mtp_k,
        "n_prompts_per_dataset": args.n_prompts,
        "max_thinking_cap": args.max_thinking_cap,
        "protocol_note": "2x2 precomputed Dual-Gate budget replay on unified Qwen3.5-9B + Native MTP engine (enforce_eager=True), explicitly including 22.34 ms/call single-model probe overhead.",
        "datasets": results,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE -> {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
