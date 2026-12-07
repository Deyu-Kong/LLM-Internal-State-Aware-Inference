#!/usr/bin/env python3
"""M1 Step 4A: Channel 1 signal ablation, discriminator ladder, calibration, and strong baselines.

Strictly enforces train -> calibration (Platt scaling + threshold selection) -> untouched test
evaluation with question-level / trace-level metrics:
- Strong baselines: Length/Position-only, Output-side Token Entropy, Hidden-State readout head (optional)
- Channel 1 Leave-One-Out 4-signal ablation (explicitly quantifying Attention Entropy drop for Plan C)
- Discriminator complexity ladder: Rule threshold vs Logistic Regression vs Shallow MLP
- Layer-group ablation (shallow / middle / deep full-attention anchor layers)
- Multi-seed reporting (default seeds 42, 43, 44) with bootstrap 95% CI by question root_id.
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--train-features", required=True, help="checkpoint_features.jsonl from train split")
    p.add_argument("--cal-features", required=True, help="checkpoint_features.jsonl from calibration split")
    p.add_argument("--test-features", required=True, help="checkpoint_features.jsonl from test split")
    p.add_argument("--target", choices=("y_red_self", "y_red_safe", "y_corr"), default="y_red_self")
    p.add_argument("--completed-only", action="store_true", help="Filter to has_end_tag==True traces")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--output-dir", default="results/runs/ch3-m1-ablation")
    return p.parse_args()


def load_rows(path: Path, *, completed_only: bool = False) -> list[dict]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if completed_only:
        rows = [r for r in rows if r.get("has_end_tag")]
    return rows


def detect_layers(rows: list[dict]) -> list[int]:
    layers = set()
    for k in rows[0]:
        if k.startswith("L") and "_attn_entropy_mean" in k:
            layers.add(int(k.split("_", 1)[0][1:]))
    return sorted(layers)


def build_feature_groups(layers: list[int]) -> dict[str, list[str]]:
    attn_cols = [f"L{l}_{m}" for l in layers for m in ("attn_entropy_mean", "attn_entropy_min", "attn_entropy_p90")]
    kv_cols = [f"L{l}_{m}" for l in layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
    drift_cols = [f"L{l}_{m}" for l in layers for m in ("depth_drift", "step_drift")]
    sim_cols = [f"L{l}_cache_sim_max" for l in layers]
    all4 = attn_cols + kv_cols + drift_cols + sim_cols

    groups = {
        "baseline_length_pos": ["thinking_token_pos", "ckpt_idx", "abs_token_pos", "prompt_len"],
        "baseline_output_entropy": ["out_token_entropy", "out_top1_prob"],
        "baseline_len_plus_out_ent": ["thinking_token_pos", "ckpt_idx", "out_token_entropy", "out_top1_prob"],
        "ch1_all_4_signals": all4,
        "ch1_no_attn_entropy": kv_cols + drift_cols + sim_cols,
        "ch1_no_kv_norm": attn_cols + drift_cols + sim_cols,
        "ch1_no_drift": attn_cols + kv_cols + sim_cols,
        "ch1_no_cache_sim": attn_cols + kv_cols + drift_cols,
        "ch1_only_attn_entropy": attn_cols,
        "ch1_only_kv_norm": kv_cols,
        "ch1_only_drift": drift_cols,
        "ch1_only_cache_sim": sim_cols,
        "ch1_all4_plus_len": all4 + ["thinking_token_pos", "ckpt_idx"],
        "ch1_no_attn_plus_len": kv_cols + drift_cols + sim_cols + ["thinking_token_pos", "ckpt_idx"],
    }

    if len(layers) >= 3:
        k = max(1, len(layers) // 3)
        shallow, mid, deep = layers[:k], layers[k : 2 * k], layers[2 * k :]
        for tag, subset in (("layers_shallow", shallow), ("layers_middle", mid), ("layers_deep", deep)):
            groups[tag] = [
                f"L{l}_{m}"
                for l in subset
                for m in ("attn_entropy_mean", "k_norm_rel", "v_norm_rel", "depth_drift", "step_drift", "cache_sim_max")
            ]
    return groups


def to_matrix(rows: list[dict], cols: list[str], target: str) -> tuple[np.ndarray, np.ndarray]:
    x = np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    y = np.array([int(r[target]) for r in rows], dtype=np.int64)
    return x, y


def fit_positive_platt(scores_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    """Fit monotone positive-slope logistic calibration (Platt scaling) on calibration split."""
    if len(set(y_cal.tolist())) < 2:
        return 1.0, 0.0
    eps = 1e-6
    p = np.clip(scores_cal, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits, y_cal)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if slope <= 0.0:
        return 1.0, 0.0
    return slope, intercept


def apply_platt(scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    eps = 1e-6
    p = np.clip(scores, eps, 1.0 - eps)
    logits = np.log(p / (1.0 - p))
    z = np.clip(slope * logits + intercept, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(probs[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def within_group_auroc(rows: list[dict], scores: np.ndarray, y: np.ndarray, group_key: str) -> tuple[float | None, int]:
    buckets: dict[Any, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        key = (r["sample_id"], r["trace_idx"]) if group_key == "trace" else r["root_id"]
        buckets[key].append(i)
    aucs = []
    for idxs in buckets.values():
        ys = y[idxs]
        if len(set(ys.tolist())) < 2:
            continue
        aucs.append(float(roc_auc_score(ys, scores[idxs])))
    if not aucs:
        return None, 0
    return float(np.mean(aucs)), len(aucs)


def root_bootstrap_auroc_ci(rows: list[dict], scores: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 42) -> list[float] | None:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_root[r["root_id"]].append(i)
    roots = sorted(by_root.keys())
    if len(roots) < 5:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        ys = y[idxs]
        if len(set(ys.tolist())) < 2:
            continue
        vals.append(float(roc_auc_score(ys, scores[idxs])))
    if len(vals) < 50:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]


def eval_predictions(rows_cal, y_cal, raw_cal, rows_test, y_test, raw_test) -> dict[str, Any]:
    slope, intercept = fit_positive_platt(raw_cal, y_cal)
    cal_test = apply_platt(raw_test, slope, intercept)
    auroc = float(roc_auc_score(y_test, raw_test)) if len(set(y_test.tolist())) == 2 else None
    auprc = float(average_precision_score(y_test, raw_test)) if len(set(y_test.tolist())) == 2 else None
    brier = float(brier_score_loss(y_test, cal_test))
    ece = compute_ece(y_test, cal_test)
    w_trace, n_trace = within_group_auroc(rows_test, raw_test, y_test, "trace")
    w_root, n_root = within_group_auroc(rows_test, raw_test, y_test, "root")
    ci = root_bootstrap_auroc_ci(rows_test, raw_test, y_test)
    return {
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auroc_95ci": ci,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "within_trace_auroc": round(w_trace, 4) if w_trace is not None else None,
        "within_trace_groups": n_trace,
        "within_root_auroc": round(w_root, 4) if w_root is not None else None,
        "within_root_groups": n_root,
        "brier_cal": round(brier, 4),
        "ece_cal": round(ece, 4),
    }


def rule_score(rows: list[dict]) -> np.ndarray:
    """Training-free rule score: low attn entropy + low step drift + high cache similarity."""
    vals = []
    for r in rows:
        ent = float(r.get("mean_attn_entropy", 0.5))
        sdrift = float(r.get("mean_step_drift", 0.5))
        sim = float(r.get("mean_cache_sim_max", 0.0))
        # Map to (0, 1) via sigmoid of unweighted interpretable combination
        z = -2.0 * (ent - 0.5) - 2.0 * (sdrift - 0.2) + 2.0 * (sim - 0.5)
        vals.append(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z)))))
    return np.array(vals, dtype=np.float64)


def run_model_family(
    kind: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_cal: np.ndarray,
    x_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_cal_s = scaler.transform(x_cal)
    x_te_s = scaler.transform(x_te)

    if kind == "logistic":
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)
    elif kind == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(32,),
            activation="relu",
            alpha=1e-2,
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")

    clf.fit(x_tr_s, y_tr)
    return clf.predict_proba(x_cal_s)[:, 1], clf.predict_proba(x_te_s)[:, 1]


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)

    rows_tr = load_rows(Path(args.train_features), completed_only=args.completed_only)
    rows_cal = load_rows(Path(args.cal_features), completed_only=args.completed_only)
    rows_te = load_rows(Path(args.test_features), completed_only=args.completed_only)

    # Hard check: no root_id leakage across splits
    r_tr = {r["root_id"] for r in rows_tr}
    r_cal = {r["root_id"] for r in rows_cal}
    r_te = {r["root_id"] for r in rows_te}
    if (r_tr & r_cal) or ((r_tr | r_cal) & r_te):
        raise RuntimeError("Cross-split root_id leakage detected in feature files!")

    layers = detect_layers(rows_tr)
    groups = build_feature_groups(layers)

    results: dict[str, Any] = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": args.target,
        "completed_only": args.completed_only,
        "full_attn_layers": layers,
        "split_sizes": {
            "train_ckpts": len(rows_tr),
            "cal_ckpts": len(rows_cal),
            "test_ckpts": len(rows_te),
            "train_pos_rate": round(float(np.mean([r[args.target] for r in rows_tr])), 4),
            "test_pos_rate": round(float(np.mean([r[args.target] for r in rows_te])), 4),
        },
        "models": {},
    }

    # 1. Training-free rule baseline
    y_cal = np.array([int(r[args.target]) for r in rows_cal], dtype=np.int64)
    y_te = np.array([int(r[args.target]) for r in rows_te], dtype=np.int64)
    results["models"]["rule_free_ch1"] = eval_predictions(
        rows_cal, y_cal, rule_score(rows_cal), rows_te, y_te, rule_score(rows_te)
    )

    # 2. Logistic probe across all feature groups (single deterministic fit, plus MLP multi-seed on key groups)
    for gname, cols in groups.items():
        x_tr, y_tr = to_matrix(rows_tr, cols, args.target)
        x_cal, _ = to_matrix(rows_cal, cols, args.target)
        x_te, _ = to_matrix(rows_te, cols, args.target)
        p_cal, p_te = run_model_family("logistic", x_tr, y_tr, x_cal, x_te, seed=args.seeds[0])
        results["models"][f"logistic::{gname}"] = {
            "num_features": len(cols),
            **eval_predictions(rows_cal, y_cal, p_cal, rows_te, y_te, p_te),
        }

    # 3. Shallow MLP multi-seed on key groups to test complexity ladder
    for gname in ("ch1_all_4_signals", "ch1_no_attn_entropy", "ch1_all4_plus_len", "baseline_len_plus_out_ent"):
        cols = groups[gname]
        x_tr, y_tr = to_matrix(rows_tr, cols, args.target)
        x_cal, _ = to_matrix(rows_cal, cols, args.target)
        x_te, _ = to_matrix(rows_te, cols, args.target)
        seed_metrics = []
        for s in args.seeds:
            p_cal, p_te = run_model_family("mlp", x_tr, y_tr, x_cal, x_te, seed=s)
            seed_metrics.append({"seed": s, **eval_predictions(rows_cal, y_cal, p_cal, rows_te, y_te, p_te)})
        aucs = [m["auroc"] for m in seed_metrics if m["auroc"] is not None]
        results["models"][f"mlp::{gname}"] = {
            "num_features": len(cols),
            "mean_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
            "std_auroc": round(float(np.std(aucs)), 4) if aucs else None,
            "per_seed": seed_metrics,
        }

    # Plan C headline delta: All 4 signals vs without Attention Entropy
    auc_all = results["models"]["logistic::ch1_all_4_signals"]["auroc"]
    auc_no_ent = results["models"]["logistic::ch1_no_attn_entropy"]["auroc"]
    if auc_all is not None and auc_no_ent is not None:
        results["plan_c_attn_entropy_delta"] = {
            "logistic_all4_auroc": auc_all,
            "logistic_no_attn_entropy_auroc": auc_no_ent,
            "delta_auroc": round(auc_all - auc_no_ent, 4),
        }

    (run_dir / "ablation_results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
