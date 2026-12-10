#!/usr/bin/env python3
"""M2.5 Batch 1 Rigor Audit: Closes CH3-P0-01, CH3-P0-02, CH3-P0-04, CH3-P1-01, CH3-P1-04, CH3-P1-07.

Key upgrades over M2 v1 script:
  1. Strictly causal token-ID prefix trigger masks (ZERO future text or total_tokens access).
  2. Strictly fail-closed Channel 2 missing/NaN handling with explicit missing counters.
  3. Total token accounting (thinking + answer tokens) + s1 checkpoint quantization deviation.
  4. Root-level cluster bootstrap 95% CIs (1000 resamples by root_id) + exact McNemar p-values
     + 2x2 paired contingency counts + Ch1-only counterfactual Gate-2 rescue audit.
  5. Honest Single-Model (3 seeds mean±std @ 22.34 ms) vs 3-Seed Ensemble (@ 67.02 ms) split.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from state_inference.thinking.checkpoints import compute_causal_checkpoint_mask_from_token_ids
from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--rollout-base", required=True)
    p.add_argument("--sig-train-dir", required=True)
    p.add_argument("--sig-cal-dir", required=True)
    p.add_argument("--sig-gsm8k-dir", required=True)
    p.add_argument("--sig-math500-dir", required=True)
    p.add_argument("--sig-aime-dir", required=True)
    p.add_argument("--ch2-eval-dir", required=True, help="Dir containing raw_*.jsonl and cal_preds_*.jsonl")
    p.add_argument("--single-probe-ms", type=float, default=22.34)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs").fit(logits.reshape(-1, 1), y)
    s, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (s, b) if s > 0 else (1.0, 0.0)


def root_cluster_bootstrap_auroc(rows: list[dict], scores: np.ndarray, y: np.ndarray, n_boot: int = 1000, seed: int = 42):
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_root[r["root_id"]].append(i)
    roots = sorted(by_root.keys())
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        ys = y[idxs]
        if len(set(ys.tolist())) == 2:
            vals.append(float(roc_auc_score(ys, scores[idxs])))
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals))]
    return [round(lo, 4), round(hi, 4)]


def root_cluster_bootstrap_acc_and_delta(
    roots_list: list[str],
    corrs_a: list[int],
    corrs_ref: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, rt in enumerate(roots_list):
        by_root[rt].append(i)
    roots = sorted(by_root.keys())
    rng = random.Random(seed)
    acc_vals, delta_vals = [], []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        a_m = sum(corrs_a[i] for i in idxs) / len(idxs)
        r_m = sum(corrs_ref[i] for i in idxs) / len(idxs)
        acc_vals.append(a_m)
        delta_vals.append(a_m - r_m)
    acc_vals.sort()
    delta_vals.sort()

    # Exact paired 2x2 counts
    b11 = sum(1 for a, r in zip(corrs_a, corrs_ref) if a == 1 and r == 1)
    b00 = sum(1 for a, r in zip(corrs_a, corrs_ref) if a == 0 and r == 0)
    b10 = sum(1 for a, r in zip(corrs_a, corrs_ref) if a == 1 and r == 0)  # early won, ref lost
    b01 = sum(1 for a, r in zip(corrs_a, corrs_ref) if a == 0 and r == 1)  # early lost, ref won
    mcnemar_p = None
    if len(roots) == len(roots_list):  # independent single-trace questions
        n_disc = b10 + b01
        mcnemar_p = round(float(binomtest(b10, n_disc, 0.5).pvalue), 4) if n_disc > 0 else 1.0

    # Question-level equal-weight accuracy (especially relevant for AIME 4 traces/root)
    q_acc = float(np.mean([np.mean([corrs_a[i] for i in idxs]) for idxs in by_root.values()]))

    return {
        "n_unique_roots": len(roots),
        "acc_point": round(float(np.mean(corrs_a)), 4),
        "acc_question_equal_weight": round(q_acc, 4),
        "acc_root_95ci": [round(acc_vals[int(0.025 * len(acc_vals))], 4), round(acc_vals[int(0.975 * len(acc_vals))], 4)],
        "delta_vs_ref": round(float(np.mean(corrs_a) - np.mean(corrs_ref)), 4),
        "delta_root_95ci": [round(delta_vals[int(0.025 * len(delta_vals))], 4), round(delta_vals[int(0.975 * len(delta_vals))], 4)],
        "paired_2x2": {"both_right": b11, "both_wrong": b00, "early_won_ref_lost": b10, "early_lost_ref_won": b01},
        "mcnemar_p_two_sided": mcnemar_p,
    }


def build_y_stable_map(rollout_dir: Path) -> dict[tuple[str, int, int], int]:
    rows = load_jsonl(rollout_dir / "checkpoint_labels.jsonl")
    out: dict[tuple[str, int, int], int] = {}
    for r in rows:
        ckpts = r.get("checkpoints") or []
        if not ckpts:
            continue
        anchor = r["final_answer"] if r.get("has_end_tag") else ckpts[-1].get("probe_answer")
        ok = True
        for i in range(len(ckpts) - 1, -1, -1):
            c = ckpts[i]
            key = (r["sample_id"], int(r["trace_idx"]), int(c["thinking_token_pos"]))
            if ok and answers_equivalent(c.get("probe_answer"), anchor):
                out[key] = 1
            else:
                ok = False
                out[key] = 0
    return out


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    decode_fn = lambda ids: tokenizer.decode(ids, skip_special_tokens=False)

    rbase = Path(args.rollout_base)
    ch2_dir = Path(args.ch2_eval_dir)

    # 1. Calibrate each seed (42, 43, 44) individually AND 3-seed ensemble on calibration
    seeds = [42, 43, 44]
    raw_cal = load_jsonl(ch2_dir / "raw_calibration.jsonl")
    y_cal = np.array([int(r["y_ckpt_corr"]) for r in raw_cal], dtype=np.int64)
    platt_by_seed = {}
    for s in seeds:
        lg = np.array([float(r[f"logit_s{s}"]) for r in raw_cal], dtype=np.float64)
        platt_by_seed[s] = fit_platt(lg, y_cal)

    ch2_audit: dict[str, Any] = {}
    ch2_maps_by_split: dict[str, dict[str, dict[tuple[str, int, int], float]]] = {}
    for split in ["calibration", "test_gsm8k", "test_math500", "test_aime"]:
        rows = load_jsonl(ch2_dir / f"raw_{split}.jsonl")
        y = np.array([int(r["y_ckpt_corr"]) for r in rows], dtype=np.int64)
        unique_roots = sorted({r["root_id"] for r in rows})
        unique_traces = sorted({(r["sample_id"], int(r["trace_idx"])) for r in rows})

        per_seed_metrics = {}
        seed_probs_stack = []
        ch2_maps_by_split[split] = {}
        for s in seeds:
            lg = np.array([float(r[f"logit_s{s}"]) for r in rows], dtype=np.float64)
            sl, ic = platt_by_seed[s]
            pr = sigmoid(sl * lg + ic)
            seed_probs_stack.append(pr)
            ch2_maps_by_split[split][f"seed_{s}"] = {
                (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
                for r, p in zip(rows, pr)
            }
            by_root = defaultdict(list)
            for idx, r in enumerate(rows):
                by_root[r["root_id"]].append(idx)
            w_aucs = [float(roc_auc_score(y[idxs], pr[idxs])) for idxs in by_root.values() if len(set(y[idxs].tolist())) == 2]
            per_seed_metrics[f"seed_{s}"] = {
                "auroc": round(float(roc_auc_score(y, pr)), 4),
                "auroc_root_95ci": root_cluster_bootstrap_auroc(rows, pr, y, n_boot=args.n_boot, seed=s),
                "auprc": round(float(average_precision_score(y, pr)), 4),
                "within_root_auroc": round(float(np.mean(w_aucs)), 4) if w_aucs else None,
                "within_root_coverage": f"{len(w_aucs)}/{len(unique_roots)}",
                "brier_cal": round(float(brier_score_loss(y, pr)), 4),
                "ece_cal": round(compute_ece(y, pr), 4),
            }

        ens_p = np.mean(np.stack(seed_probs_stack, axis=0), axis=0)
        ch2_maps_by_split[split]["ensemble"] = {
            (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
            for r, p in zip(rows, ens_p)
        }
        by_root = defaultdict(list)
        for idx, r in enumerate(rows):
            by_root[r["root_id"]].append(idx)
        w_aucs_e = [float(roc_auc_score(y[idxs], ens_p[idxs])) for idxs in by_root.values() if len(set(y[idxs].tolist())) == 2]
        ch2_audit[split] = {
            "n_unique_roots": len(unique_roots),
            "n_traces": len(unique_traces),
            "n_ckpts": len(rows),
            "pos_rate": round(float(y.mean()), 4),
            "single_model_mean_auroc": round(float(np.mean([per_seed_metrics[f"seed_{s}"]["auroc"] for s in seeds])), 4),
            "single_model_std_auroc": round(float(np.std([per_seed_metrics[f"seed_{s}"]["auroc"] for s in seeds])), 4),
            "single_model_mean_brier": round(float(np.mean([per_seed_metrics[f"seed_{s}"]["brier_cal"] for s in seeds])), 4),
            "single_model_latency_ms": args.single_probe_ms,
            "per_seed": per_seed_metrics,
            "ensemble": {
                "auroc": round(float(roc_auc_score(y, ens_p)), 4),
                "auroc_root_95ci": root_cluster_bootstrap_auroc(rows, ens_p, y, n_boot=args.n_boot, seed=42),
                "auprc": round(float(average_precision_score(y, ens_p)), 4),
                "within_root_auroc": round(float(np.mean(w_aucs_e)), 4) if w_aucs_e else None,
                "within_root_coverage": f"{len(w_aucs_e)}/{len(unique_roots)}",
                "brier_cal": round(float(brier_score_loss(y, ens_p)), 4),
                "ece_cal": round(compute_ece(y, ens_p), 4),
                "ensemble_latency_ms": round(args.single_probe_ms * len(seeds), 2),
            },
        }

    # 2. Fit Channel 1 Plan C pure-internal (NO position) on y_stable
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
    y_cal_s = np.array([cal_stab[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in cal_f])

    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42).fit(sc.fit_transform(x_tr), y_tr)
    eps = 1e-6
    p_cal_r = np.clip(clf.predict_proba(sc.transform(x_cal))[:, 1], eps, 1 - eps)
    s_c1, b_c1 = fit_platt(np.log(p_cal_r / (1 - p_cal_r)), y_cal_s)

    def _predict_ch1(feat_rows: list[dict]) -> dict[tuple[str, int, int], float]:
        x = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in ch1_cols] for r in feat_rows]))
        pr = np.clip(clf.predict_proba(sc.transform(x))[:, 1], eps, 1 - eps)
        probs = sigmoid(s_c1 * np.log(pr / (1 - pr)) + b_c1)
        return {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p) for r, p in zip(feat_rows, probs)}

    # 3. Run strict causal P0-fixed evaluation across test_gsm8k, test_math500, test_aime
    sig_dirs = {
        "test_gsm8k": Path(args.sig_gsm8k_dir),
        "test_math500": Path(args.sig_math500_dir),
        "test_aime": Path(args.sig_aime_dir),
    }
    _, end_tag = default_thinking_tags(args.model_family)
    exp3_audit: dict[str, Any] = {}

    for split, sdir in sig_dirs.items():
        te_f = load_jsonl(sdir / "checkpoint_features.jsonl")
        ch1_map = _predict_ch1(te_f)
        labels = load_jsonl(rbase / split / "checkpoint_labels.jsonl")
        traces = load_jsonl(rbase / split / "traces.jsonl")
        tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}

        # Pre-tokenize thinking text ONCE (strictly causal slicing in trigger mask!)
        records = []
        for lb in labels:
            sid, tidx = lb["sample_id"], int(lb["trace_idx"])
            tr = tmap[(sid, tidx)]
            think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
            ref = lb.get("reference_answer")
            ckpts = []
            for c in lb.get("checkpoints") or []:
                pos = int(c["thinking_token_pos"])
                probe_ans_toks = len(tokenizer.encode(c.get("probe_completion") or "", add_special_tokens=False)) + 8  # close tag + box prefix
                ckpts.append(
                    {
                        "thinking_token_pos": pos,
                        "ckpt_correct": int(answers_equivalent(c.get("probe_answer"), ref)),
                        "probe_ans_tokens": probe_ans_toks,
                        "key": (sid, tidx, pos),
                    }
                )
            if lb.get("has_end_tag"):
                ref_corr = int(bool(lb.get("final_answer_correct")))
                ref_think_tok = int(lb["thinking_tokens"])
                ref_ans_tok = int(lb.get("answer_tokens", 0))
            elif ckpts:
                ref_corr = ckpts[-1]["ckpt_correct"]
                ref_think_tok = ckpts[-1]["thinking_token_pos"]
                ref_ans_tok = ckpts[-1]["probe_ans_tokens"]
            else:
                ref_corr = 0
                ref_think_tok = int(lb["thinking_tokens"])
                ref_ans_tok = 0

            # Precompute STRICTLY CAUSAL trigger masks per trigger kind
            positions = [c["thinking_token_pos"] for c in ckpts]
            causal_masks = {
                tk: compute_causal_checkpoint_mask_from_token_ids(think_ids, positions, decode_fn, tk, min_tokens=24)
                for tk in ("fixed_stride_128", "fixed_stride_256", "paragraph_boundary", "reflection_anchor")
            }
            records.append(
                {
                    "sample_id": sid,
                    "root_id": lb["root_id"],
                    "trace_idx": tidx,
                    "has_end_tag": bool(lb.get("has_end_tag")),
                    "thinking_tokens": int(lb["thinking_tokens"]),
                    "answer_tokens": int(lb.get("answer_tokens", 0)),
                    "ref_corr": ref_corr,
                    "ref_think_tok": ref_think_tok,
                    "ref_total_tok": ref_think_tok + ref_ans_tok,
                    "ckpts": ckpts,
                    "causal_masks": causal_masks,
                }
            )

        roots_list = [r["root_id"] for r in records]
        ref_corrs = [r["ref_corr"] for r in records]
        full_think_mean = float(np.mean([r["ref_think_tok"] for r in records]))
        full_total_mean = float(np.mean([r["ref_total_tok"] for r in records]))

        # Audit s1 checkpoint quantization deviation (CH3-P0-04)
        s1_quant = {}
        for B in (1024, 2048, 4096):
            devs, corrs, t_toks, tot_toks = [], [], [], []
            for r in records:
                if r["has_end_tag"] and r["thinking_tokens"] <= B:
                    corrs.append(r["ref_corr"])
                    t_toks.append(r["thinking_tokens"])
                    tot_toks.append(r["thinking_tokens"] + r["answer_tokens"])
                    devs.append(0)
                else:
                    elig = [c for c in r["ckpts"] if c["thinking_token_pos"] <= B]
                    if elig:
                        c = elig[-1]
                        corrs.append(c["ckpt_correct"])
                        t_toks.append(c["thinking_token_pos"])
                        tot_toks.append(c["thinking_token_pos"] + c["probe_ans_tokens"])
                        devs.append(B - c["thinking_token_pos"])
                    else:
                        corrs.append(r["ref_corr"])
                        t_toks.append(r["ref_think_tok"])
                        tot_toks.append(r["ref_total_tok"])
                        devs.append(0)
            s1_quant[f"B={B}"] = {
                **root_cluster_bootstrap_acc_and_delta(roots_list, corrs, ref_corrs, n_boot=args.n_boot),
                "mean_thinking_tokens": round(float(np.mean(t_toks)), 1),
                "mean_total_tokens": round(float(np.mean(tot_toks)), 1),
                "total_token_saving_pct": round((1.0 - float(np.mean(tot_toks)) / full_total_mean) * 100.0, 2),
                "budget_quant_dev_mean_tok": round(float(np.mean(devs)), 1),
                "budget_quant_dev_max_tok": int(max(devs)),
            }

        def _run_policy(
            mode: str,
            w: int,
            tau1: float,
            tau2: float,
            trigger_kind: str,
            ch2_source: str | None,
            latency_per_call_ms: float,
        ) -> tuple[dict[str, Any], list[int]]:
            ch2_map = ch2_maps_by_split[split][ch2_source] if ch2_source else {}
            corrs, t_toks, tot_toks, calls = [], [], [], []
            ch2_missing, fail_closed = 0, 0
            for r in records:
                cfg = DualGateConfig(
                    min_thinking_tokens=256,
                    max_thinking_tokens=8192,
                    confirm_window=w,
                    redundancy_threshold=tau1,
                    confidence_threshold=tau2,
                    mode=mode,
                    end_think_token=end_tag,
                )
                ctrl = DualGateThinkingController(cfg)
                stopped = None
                for c, elig in zip(r["ckpts"], r["causal_masks"][trigger_kind]):
                    ctrl.thinking_tokens = c["thinking_token_pos"]
                    if not elig:
                        continue
                    s1 = ch1_map.get(c["key"])
                    s2 = ch2_map.get(c["key"])
                    if mode == "channel1_only":
                        if s1 is None:
                            continue
                        dec = ctrl.evaluate_step(True, redundancy_fn=lambda v=s1: v)
                    elif mode == "channel2_only":
                        if s2 is None:
                            ch2_missing += 1
                        dec = ctrl.evaluate_step(True, probe_confidence_fn=lambda v=s2: v)
                    else:  # dual_gate (strictly fail-closed!)
                        if s1 is None:
                            continue
                        if s2 is None:
                            ch2_missing += 1
                        dec = ctrl.evaluate_step(
                            True,
                            redundancy_fn=lambda v=s1: v,
                            probe_confidence_fn=lambda v=s2: v,
                        )
                    if dec.action == "fail_closed":
                        fail_closed += 1
                    elif dec.action in ("early_stop", "budget_stop"):
                        stopped = c
                        break
                if stopped is not None:
                    corrs.append(stopped["ckpt_correct"])
                    t_toks.append(stopped["thinking_token_pos"])
                    tot_toks.append(stopped["thinking_token_pos"] + stopped["probe_ans_tokens"])
                else:
                    corrs.append(r["ref_corr"])
                    t_toks.append(r["ref_think_tok"])
                    tot_toks.append(r["ref_total_tok"])
                calls.append(ctrl.stats.gate2_calls)

            stats = root_cluster_bootstrap_acc_and_delta(roots_list, corrs, ref_corrs, n_boot=args.n_boot)
            mt = float(np.mean(t_toks))
            mtot = float(np.mean(tot_toks))
            mc = float(np.mean(calls))
            return (
                {
                    **stats,
                    "mean_thinking_tokens": round(mt, 1),
                    "thinking_saving_pct": round((1.0 - mt / full_think_mean) * 100.0, 2),
                    "mean_total_tokens": round(mtot, 1),
                    "total_token_saving_pct": round((1.0 - mtot / full_total_mean) * 100.0, 2),
                    "mean_ch2_calls": round(mc, 3),
                    "mean_ch2_overhead_ms": round(mc * latency_per_call_ms, 2),
                    "ch2_missing_count": ch2_missing,
                    "fail_closed_count": fail_closed,
                },
                corrs,
            )

        # Evaluate Single-Model (3 seeds independently) vs Ensemble for Balanced & Conservative Dual-Gate
        def _eval_single_and_ens(w: int, tau1: float, tau2: float, trigger_kind: str = "fixed_stride_128") -> dict:
            ch1_res, ch1_corrs = _run_policy("channel1_only", w, tau1, tau2, trigger_kind, None, 0.0)
            per_s = {}
            for s in seeds:
                res_s, corrs_s = _run_policy("dual_gate", w, tau1, tau2, trigger_kind, f"seed_{s}", args.single_probe_ms)
                # Ch1-only counterfactual comparison on EXACT SAME (W, tau1)
                rescued = sum(1 for dg, c1 in zip(corrs_s, ch1_corrs) if dg == 1 and c1 == 0)
                harmed = sum(1 for dg, c1 in zip(corrs_s, ch1_corrs) if dg == 0 and c1 == 1)
                res_s["vs_ch1_same_tau1_counterfactual"] = {
                    "ch1_only_acc": ch1_res["acc_point"],
                    "net_rescued_by_gate2": rescued,
                    "net_harmed_by_gate2": harmed,
                    "net_gain_traces": rescued - harmed,
                }
                per_s[f"seed_{s}"] = res_s

            ens_res, ens_corrs = _run_policy("dual_gate", w, tau1, tau2, trigger_kind, "ensemble", args.single_probe_ms * len(seeds))
            rescued_e = sum(1 for dg, c1 in zip(ens_corrs, ch1_corrs) if dg == 1 and c1 == 0)
            harmed_e = sum(1 for dg, c1 in zip(ens_corrs, ch1_corrs) if dg == 0 and c1 == 1)
            ens_res["vs_ch1_same_tau1_counterfactual"] = {
                "ch1_only_acc": ch1_res["acc_point"],
                "net_rescued_by_gate2": rescued_e,
                "net_harmed_by_gate2": harmed_e,
                "net_gain_traces": rescued_e - harmed_e,
            }
            return {
                "ch1_only_same_tau1": ch1_res,
                "single_model_3seed_mean_acc": round(float(np.mean([per_s[f"seed_{s}"]["acc_point"] for s in seeds])), 4),
                "single_model_3seed_std_acc": round(float(np.std([per_s[f"seed_{s}"]["acc_point"] for s in seeds])), 4),
                "single_model_3seed_mean_think_tok": round(float(np.mean([per_s[f"seed_{s}"]["mean_thinking_tokens"] for s in seeds])), 1),
                "single_model_3seed_mean_total_tok": round(float(np.mean([per_s[f"seed_{s}"]["mean_total_tokens"] for s in seeds])), 1),
                "single_model_3seed_mean_overhead_ms": round(float(np.mean([per_s[f"seed_{s}"]["mean_ch2_overhead_ms"] for s in seeds])), 2),
                "per_seed": per_s,
                "ensemble_3seed": ens_res,
            }

        # Causal granularity ablation using single model seed_42 AND ensemble
        gran_causal = {}
        for tk in ("fixed_stride_128", "fixed_stride_256", "paragraph_boundary", "reflection_anchor"):
            s42, _ = _run_policy("dual_gate", 1, 0.50, 0.70, tk, "seed_42", args.single_probe_ms)
            ens, _ = _run_policy("dual_gate", 1, 0.50, 0.70, tk, "ensemble", args.single_probe_ms * len(seeds))
            gran_causal[tk] = {"single_seed42": s42, "ensemble_3seed": ens}

        ch2_only_s42, _ = _run_policy("channel2_only", 1, 0.50, 0.90, "fixed_stride_128", "seed_42", args.single_probe_ms)
        ch2_only_ens, _ = _run_policy("channel2_only", 1, 0.50, 0.90, "fixed_stride_128", "ensemble", args.single_probe_ms * len(seeds))

        exp3_audit[split] = {
            "full_budget_reference_8192": {
                "acc_point": round(float(np.mean(ref_corrs)), 4),
                "mean_thinking_tokens": round(full_think_mean, 1),
                "mean_total_tokens": round(full_total_mean, 1),
            },
            "s1_budget_at_checkpoint_quantization": s1_quant,
            "ch2_only_tau2_0.90": {"single_seed42": ch2_only_s42, "ensemble_3seed": ch2_only_ens},
            "dual_gate_balanced_W1_0.50_0.70": _eval_single_and_ens(1, 0.50, 0.70),
            "dual_gate_conservative_W2_0.70_0.85": _eval_single_and_ens(2, 0.70, 0.85),
            "causal_granularity_ablation_W1_0.50_0.70": gran_causal,
        }

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "ch2_ckpt_corr_root_ci_audit": ch2_audit,
        "exp3_p0_fixed_audit": exp3_audit,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Crisp summary print
    print("=== [CH2 y_ckpt_corr] SINGLE-MODEL vs ENSEMBLE + ROOT 95% CI ===")
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        c = ch2_audit[sp]
        e = c["ensemble"]
        print(
            f"  {sp:12s} roots={c['n_unique_roots']:3d} ckpts={c['n_ckpts']:4d} | "
            f"1-model: {c['single_model_mean_auroc']:.4f}±{c['single_model_std_auroc']:.4f} Brier={c['single_model_mean_brier']:.4f} ({c['single_model_latency_ms']}ms) | "
            f"Ens: {e['auroc']:.4f} CI={e['auroc_root_95ci']} wRt={e['within_root_auroc']} ({e['within_root_coverage']}) Brier={e['brier_cal']:.4f} ({e['ensemble_latency_ms']}ms)"
        )

    print("\n=== [EXP-3 P0-FIXED] CONSERVATIVE (W=2, 0.70, 0.85) & BALANCED (W=1, 0.50, 0.70) ===")
    for sp in ("test_gsm8k", "test_math500", "test_aime"):
        e = exp3_audit[sp]
        ref = e["full_budget_reference_8192"]
        print(f"\n[{sp}] Full-Budget Ref: acc={ref['acc_point']*100:.1f}% think={ref['mean_thinking_tokens']} total={ref['mean_total_tokens']}")
        for tag in ("dual_gate_balanced_W1_0.50_0.70", "dual_gate_conservative_W2_0.70_0.85"):
            obj = e[tag]
            ens = obj["ensemble_3seed"]
            cf = ens["vs_ch1_same_tau1_counterfactual"]
            print(
                f"  {tag:36s} | 1-model={obj['single_model_3seed_mean_acc']*100:.1f}±{obj['single_model_3seed_std_acc']*100:.1f}% "
                f"(tot={obj['single_model_3seed_mean_total_tok']}, {obj['single_model_3seed_mean_overhead_ms']}ms) | "
                f"Ens={ens['acc_point']*100:.1f}% Δ={ens['delta_vs_ref']*100:+.1f}pp CI={[round(x*100,1) for x in ens['delta_root_95ci']]} "
                f"p_mcnemar={ens['mcnemar_p_two_sided']} tot_save={ens['total_token_saving_pct']}% "
                f"vsCh1_net={cf['net_gain_traces']:+d} (+{cf['net_rescued_by_gate2']}/-{cf['net_harmed_by_gate2']}) miss={ens['ch2_missing_count']}"
            )
        print("  [Strictly-Causal Token-ID Granularity Ablation (seed_42)]")
        for tk, g in e["causal_granularity_ablation_W1_0.50_0.70"].items():
            m = g["single_seed42"]
            print(f"    {tk:20s}: acc={m['acc_point']*100:.1f}% think={m['mean_thinking_tokens']} tot_save={m['total_token_saving_pct']}% ch2={m['mean_ch2_calls']} ({m['mean_ch2_overhead_ms']}ms)")


if __name__ == "__main__":
    main()
