#!/usr/bin/env python3
"""M2.5 Batch 4A (CH3-P1-02): ONE-SHOT Confirmative Final Holdout Evaluation.

Evaluates the COMPLETELY FROZEN system (Ch1 Plan C pure-internal `y_stable` fitted only on
`train` + Platt-calibrated on `calibration`; Ch2 Active KV Probe 3-seed weights trained only on
`train` + Platt-calibrated on `calibration`; frozen thresholds `W=2, tau1=0.70, tau2=0.85` and
`W=1, tau1=0.50, tau2=0.70`) on a NEVER-TOUCHED Final Holdout split (`final_holdout_gsm8k300`,
300 GSM8K test questions with verified 0 root_id / question_hash overlap).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from state_inference.thinking.checkpoints import compute_causal_checkpoint_mask_from_token_ids
from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_ch3_m25_rigor import (
    build_y_stable_map,
    compute_ece,
    fit_platt,
    load_jsonl,
    root_cluster_bootstrap_acc_and_delta,
    root_cluster_bootstrap_auroc,
    sigmoid,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--train-cal-rollout-base", default="results/runs/ch3-m1-rollouts/m1-full-qwen35-9b-001")
    p.add_argument("--sig-train-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-train-001")
    p.add_argument("--sig-cal-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-calibration-001")
    p.add_argument("--ch2-cal-raw-jsonl", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001/eval_splits/raw_calibration.jsonl")
    p.add_argument("--holdout-rollout-dir", required=True)
    p.add_argument("--holdout-sig-dir", required=True)
    p.add_argument("--holdout-ch2-raw-jsonl", required=True)
    p.add_argument("--single-probe-ms", type=float, default=22.34)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    rbase = Path(args.train_cal_rollout_base)
    h_rdir = Path(args.holdout_rollout_dir)
    h_sdir = Path(args.holdout_sig_dir)
    seeds = [42, 43, 44]

    # 0. Verify ZERO root_id leakage against train + calibration + core_eval
    used_roots = set()
    for sp in ("train", "calibration", "test_gsm8k", "test_math500", "test_aime"):
        for r in load_jsonl(rbase / sp / "traces.jsonl"):
            used_roots.add(r["root_id"])
    h_traces = load_jsonl(h_rdir / "traces.jsonl")
    h_roots = {t["root_id"] for t in h_traces}
    overlap = len(h_roots & used_roots)
    if overlap != 0:
        raise RuntimeError(f"FINAL HOLDOUT LEAKAGE DETECTED: {overlap} overlapping root_ids!")

    # 1. Fit frozen Ch2 Platt scalers ONLY on calibration
    cal_raw = load_jsonl(Path(args.ch2_cal_raw_jsonl))
    y_cal = np.array([int(r["y_ckpt_corr"]) for r in cal_raw], dtype=np.int64)
    platt_params = {s: fit_platt(np.array([float(r[f"logit_s{s}"]) for r in cal_raw]), y_cal) for s in seeds}

    h_raw = load_jsonl(Path(args.holdout_ch2_raw_jsonl))
    y_h = np.array([int(r["y_ckpt_corr"]) for r in h_raw], dtype=np.int64)
    unique_roots = sorted({r["root_id"] for r in h_raw})

    ch2_maps: dict[str, dict[tuple[str, int, int], float]] = {}
    per_seed_ch2 = {}
    seed_stack = []
    for s in seeds:
        sl, ic = platt_params[s]
        pr = sigmoid(sl * np.array([float(r[f"logit_s{s}"]) for r in h_raw]) + ic)
        seed_stack.append(pr)
        ch2_maps[f"seed_{s}"] = {
            (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
            for r, p in zip(h_raw, pr)
        }
        by_root = defaultdict(list)
        for idx, r in enumerate(h_raw):
            by_root[r["root_id"]].append(idx)
        w_aucs = [float(roc_auc_score(y_h[idxs], pr[idxs])) for idxs in by_root.values() if len(set(y_h[idxs].tolist())) == 2]
        per_seed_ch2[f"seed_{s}"] = {
            "auroc": round(float(roc_auc_score(y_h, pr)), 4),
            "auroc_root_95ci": root_cluster_bootstrap_auroc(h_raw, pr, y_h, n_boot=args.n_boot, seed=s),
            "auprc": round(float(average_precision_score(y_h, pr)), 4),
            "within_root_auroc": round(float(np.mean(w_aucs)), 4) if w_aucs else None,
            "within_root_coverage": f"{len(w_aucs)}/{len(unique_roots)}",
            "brier_cal": round(float(brier_score_loss(y_h, pr)), 4),
            "ece_cal": round(compute_ece(y_h, pr), 4),
        }

    ens_p = np.mean(np.stack(seed_stack, axis=0), axis=0)
    ch2_maps["ensemble"] = {
        (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
        for r, p in zip(h_raw, ens_p)
    }
    by_root = defaultdict(list)
    for idx, r in enumerate(h_raw):
        by_root[r["root_id"]].append(idx)
    w_aucs_e = [float(roc_auc_score(y_h[idxs], ens_p[idxs])) for idxs in by_root.values() if len(set(y_h[idxs].tolist())) == 2]
    ch2_audit = {
        "n_unique_roots": len(unique_roots),
        "n_traces": len(h_traces),
        "n_ckpts": len(h_raw),
        "pos_rate": round(float(y_h.mean()), 4),
        "single_model_mean_auroc": round(float(np.mean([per_seed_ch2[f"seed_{s}"]["auroc"] for s in seeds])), 4),
        "single_model_std_auroc": round(float(np.std([per_seed_ch2[f"seed_{s}"]["auroc"] for s in seeds])), 4),
        "single_model_mean_brier": round(float(np.mean([per_seed_ch2[f"seed_{s}"]["brier_cal"] for s in seeds])), 4),
        "per_seed": per_seed_ch2,
        "ensemble": {
            "auroc": round(float(roc_auc_score(y_h, ens_p)), 4),
            "auroc_root_95ci": root_cluster_bootstrap_auroc(h_raw, ens_p, y_h, n_boot=args.n_boot, seed=42),
            "auprc": round(float(average_precision_score(y_h, ens_p)), 4),
            "within_root_auroc": round(float(np.mean(w_aucs_e)), 4) if w_aucs_e else None,
            "within_root_coverage": f"{len(w_aucs_e)}/{len(unique_roots)}",
            "brier_cal": round(float(brier_score_loss(y_h, ens_p)), 4),
            "ece_cal": round(compute_ece(y_h, ens_p), 4),
        },
    }

    # 2. Fit frozen Ch1 Plan C pure-internal (`y_stable`) ONLY on train + calibrate on calibration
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

    h_f = load_jsonl(h_sdir / "checkpoint_features.jsonl")
    x_h = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in ch1_cols] for r in h_f]))
    pr_h = np.clip(clf.predict_proba(sc.transform(x_h))[:, 1], eps, 1 - eps)
    probs_c1 = sigmoid(s_c1 * np.log(pr_h / (1 - pr_h)) + b_c1)
    ch1_map = {(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p) for r, p in zip(h_f, probs_c1)}

    # 3. Run ONE frozen confirmative pass on holdout
    labels = load_jsonl(h_rdir / "checkpoint_labels.jsonl")
    tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in h_traces}
    _, end_tag = default_thinking_tags(args.model_family)

    records = []
    for lb in labels:
        sid, tidx = lb["sample_id"], int(lb["trace_idx"])
        tr = tmap[(sid, tidx)]
        think_ids = tokenizer.encode(tr.get("thinking_text", ""), add_special_tokens=False)
        ref = lb.get("reference_answer")
        ckpts = []
        for c in lb.get("checkpoints") or []:
            pos = int(c["thinking_token_pos"])
            probe_ans_toks = len(tokenizer.encode(c.get("probe_completion") or "", add_special_tokens=False)) + 8
            ckpts.append(
                {
                    "pos": pos,
                    "correct": int(answers_equivalent(c.get("probe_answer"), ref)),
                    "probe_ans_tokens": probe_ans_toks,
                }
            )
        ckpts.sort(key=lambda x: x["pos"])
        full_think = int(tr["thinking_tokens"])
        full_ans = int(tr.get("answer_tokens") or 0)
        has_end = bool(lb.get("has_end_tag"))
        if has_end:
            ref_corr = int(lb["final_answer_correct"])
            ref_total = full_think + full_ans
        elif ckpts:
            ref_corr = ckpts[-1]["correct"]
            ref_total = full_think + ckpts[-1]["probe_ans_tokens"]
        else:
            ref_corr = 0
            ref_total = full_think + full_ans
        records.append(
            {
                "sample_id": sid,
                "root_id": lb["root_id"],
                "trace_idx": tidx,
                "has_end_tag": has_end,
                "full_think": full_think,
                "full_ans": full_ans,
                "ref_total": ref_total,
                "ref_corr": ref_corr,
                "think_ids": think_ids,
                "ckpts": ckpts,
            }
        )

    roots_list = [r["root_id"] for r in records]
    ref_corrs = [r["ref_corr"] for r in records]
    full_think_mean = float(np.mean([r["full_think"] for r in records]))
    full_total_mean = float(np.mean([r["ref_total"] for r in records]))

    def _run_policy(mode: str, w: int, tau1: float, tau2: float, ch2_key: str | None, probe_ms: float):
        corrs, thinks, totals, g2_calls, miss_cnt, fail_closed_cnt, risk_int = [], [], [], [], 0, 0, 0
        c2map = ch2_maps[ch2_key] if ch2_key is not None else {}
        for rec in records:
            ckpts = rec["ckpts"]
            if not ckpts:
                corrs.append(rec["ref_corr"])
                thinks.append(rec["full_think"])
                totals.append(rec["ref_total"])
                g2_calls.append(0)
                continue
            ctrl = DualGateThinkingController(
                DualGateConfig(
                    min_thinking_tokens=128,
                    max_thinking_tokens=8192,
                    confirm_window=w,
                    redundancy_threshold=tau1,
                    confidence_threshold=tau2,
                    mode=mode,
                    end_think_token=end_tag,
                )
            )
            stopped = None
            for c in ckpts:
                pos = c["pos"]
                ctrl.thinking_tokens = pos
                key = (rec["sample_id"], rec["trace_idx"], pos)
                r_val = ch1_map.get(key)
                c2_val = c2map.get(key) if ch2_key is not None else None
                if ch2_key is not None and c2_val is None:
                    miss_cnt += 1
                dec = ctrl.evaluate_step(
                    is_checkpoint=True,
                    redundancy_fn=(lambda v=r_val: float(v)) if r_val is not None else None,
                    probe_confidence_fn=(lambda v=c2_val: v) if ch2_key is not None else None,
                )
                if dec.action == "early_stop":
                    stopped = c
                    break
            fail_closed_cnt += ctrl.stats.fail_closed_count
            risk_int += ctrl.stats.risk_interceptions
            g2_calls.append(ctrl.stats.gate2_calls)
            if stopped is not None:
                corrs.append(stopped["correct"])
                thinks.append(stopped["pos"])
                totals.append(stopped["pos"] + stopped["probe_ans_tokens"])
            else:
                corrs.append(rec["ref_corr"])
                thinks.append(rec["full_think"])
                totals.append(rec["ref_total"])

        stats = root_cluster_bootstrap_acc_and_delta(roots_list, corrs, ref_corrs, n_boot=args.n_boot, seed=42)
        mt = float(np.mean(thinks))
        mtot = float(np.mean(totals))
        mg2 = float(np.mean(g2_calls))
        stats.update(
            {
                "mean_thinking_tokens": round(mt, 1),
                "thinking_saving_pct": round((1.0 - mt / max(full_think_mean, 1.0)) * 100.0, 2),
                "mean_total_tokens": round(mtot, 1),
                "total_token_saving_pct": round((1.0 - mtot / max(full_total_mean, 1.0)) * 100.0, 2),
                "mean_ch2_calls": round(mg2, 2),
                "mean_ch2_overhead_ms": round(mg2 * probe_ms, 2),
                "ch2_missing_count": miss_cnt,
                "fail_closed_count": fail_closed_cnt,
                "risk_interceptions": risk_int,
            }
        )
        return stats, corrs

    def _eval_pair(w: int, tau1: float, tau2: float):
        ch1_res, ch1_corrs = _run_policy("channel1_only", w, tau1, tau2, None, 0.0)
        per_s = {}
        for s in seeds:
            rs, cs = _run_policy("dual_gate", w, tau1, tau2, f"seed_{s}", args.single_probe_ms)
            resc = sum(1 for a, b in zip(cs, ch1_corrs) if a == 1 and b == 0)
            harm = sum(1 for a, b in zip(cs, ch1_corrs) if a == 0 and b == 1)
            rs["vs_ch1_same_tau1_counterfactual"] = {
                "ch1_only_acc": ch1_res["acc_point"],
                "net_rescued_by_gate2": resc,
                "net_harmed_by_gate2": harm,
                "net_gain_traces": resc - harm,
            }
            per_s[f"seed_{s}"] = rs
        ens_res, ens_corrs = _run_policy("dual_gate", w, tau1, tau2, "ensemble", args.single_probe_ms * len(seeds))
        resc_e = sum(1 for a, b in zip(ens_corrs, ch1_corrs) if a == 1 and b == 0)
        harm_e = sum(1 for a, b in zip(ens_corrs, ch1_corrs) if a == 0 and b == 1)
        ens_res["vs_ch1_same_tau1_counterfactual"] = {
            "ch1_only_acc": ch1_res["acc_point"],
            "net_rescued_by_gate2": resc_e,
            "net_harmed_by_gate2": harm_e,
            "net_gain_traces": resc_e - harm_e,
        }
        return {
            "ch1_only_same_tau1": ch1_res,
            "single_model_3seed_mean_acc": round(float(np.mean([per_s[f"seed_{s}"]["acc_point"] for s in seeds])), 4),
            "single_model_3seed_std_acc": round(float(np.std([per_s[f"seed_{s}"]["acc_point"] for s in seeds])), 4),
            "single_model_3seed_mean_total_tok": round(float(np.mean([per_s[f"seed_{s}"]["mean_total_tokens"] for s in seeds])), 1),
            "single_model_3seed_mean_overhead_ms": round(float(np.mean([per_s[f"seed_{s}"]["mean_ch2_overhead_ms"] for s in seeds])), 2),
            "per_seed": per_s,
            "ensemble_3seed": ens_res,
        }

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "holdout_name": "final_holdout_gsm8k300",
        "cross_split_root_overlap": overlap,
        "frozen_protocol": {
            "ch1_fitted_on": "train + calibration only (y_stable, Plan C pure internal)",
            "ch2_weights": "frozen 3-seed weights from m2-ch2-ckptcorr-qwen35-001",
            "platt_calibrated_on": "calibration only",
            "thresholds_frozen_before_eval": [
                {"name": "conservative", "W": 2, "tau1": 0.70, "tau2": 0.85},
                {"name": "balanced", "W": 1, "tau1": 0.50, "tau2": 0.70},
            ],
        },
        "channel2_discrimination": ch2_audit,
        "full_budget_reference_8192": {
            "acc_point": round(float(np.mean(ref_corrs)), 4),
            "mean_thinking_tokens": round(full_think_mean, 1),
            "mean_total_tokens": round(full_total_mean, 1),
        },
        "dual_gate_conservative_W2_0.70_0.85": _eval_pair(2, 0.70, 0.85),
        "dual_gate_balanced_W1_0.50_0.70": _eval_pair(1, 0.50, 0.70),
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
