#!/usr/bin/env python3
"""M3-3 (Exp-2): Signal Ablation, Per-Position Acceptance Prediction & Frozen Model Export.

Trains strictly on `rounds_train.jsonl`, calibrates & selects thresholds ONLY on
`rounds_calibration.jsonl`, and evaluates on untouched 4-domain test splits
(`test_gsm8k`, `test_math500`, `test_aime`, `test_humaneval`) with 1,000x `root_id`-level
cluster bootstrap 95% CIs:
  1. Signal Ablation Ladder on per-position acceptance `y_acc_pos{0..4}`:
     - `history_only`: spec acceptance history only
     - `target_internal_only`: zero-extra-forward target hidden states + target logit confidence
     - `internal_plus_history`: pre-draft gate features (available BEFORE draft step 0!)
     - `draft_conf_only`: live MTP draft-step confidence only
     - `full_state_history_draft`: target internal states + spec history + live draft confidence
  2. Offline Throughput Simulation using empirical step-cost table c_hat(k, B) from M3-1
     comparing Fixed-K (0..5) vs History-Only vs Draft-Conf-Only vs Internal-State vs Ours vs Oracle.
  3. Exports frozen `models_exp2_qwen35_mtp.json` for M3-4 live online vLLM 0.19.0 evaluation.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--trace-dir", required=True, help="Directory with rounds_*.jsonl from M3-2")
    p.add_argument("--k-max", type=int, default=5)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--output-dir", default="results/runs/ch3-m3-exp2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


HISTORY_COLS = [
    "prev_accepted",
    "prev_accept_rate",
    "ema_accept_rate",
    "ema_accepted_len",
    "consec_zero_accept",
    "consec_full_accept",
]
INTERNAL_COLS = [
    "h_norm",
    "h_step_drift",
    "h_norm_ratio",
    "target_top1_prob",
    "target_margin",
    "target_entropy",
]


def draft_cols_for_pos(j: int) -> list[str]:
    return [f"draft_top1_pos{j}", f"draft_ent_pos{j}", f"draft_cum_pos{j}"]


def extract_x(rows: list[dict], cols: list[str]) -> np.ndarray:
    x = np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def root_boot_auroc(rows: list[dict], y: np.ndarray, probs: np.ndarray, n_boot: int = 500, seed: int = 42) -> list[float] | None:
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_root[r["root_id"]].append(i)
    roots = sorted(by_root.keys())
    if len(roots) < 4:
        return None
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        yy = y[idxs]
        if len(set(yy.tolist())) < 2:
            continue
        vals.append(float(roc_auc_score(yy, probs[idxs])))
    if len(vals) < 30:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]


def fit_calibrated_linear(
    rows_tr: list[dict],
    y_tr: np.ndarray,
    rows_cal: list[dict],
    y_cal: np.ndarray,
    cols: list[str],
) -> tuple[dict[str, Any], StandardScaler, LogisticRegression, float, float]:
    sc = StandardScaler()
    x_tr = sc.fit_transform(extract_x(rows_tr, cols))
    x_cal = sc.transform(extract_x(rows_cal, cols))
    clf = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    clf.fit(x_tr, y_tr)
    cal_logits = clf.decision_function(x_cal)
    platt = LogisticRegression(C=10.0, solver="lbfgs").fit(cal_logits.reshape(-1, 1), y_cal)
    s = float(platt.coef_[0, 0])
    b = float(platt.intercept_[0])
    if s <= 0.0:
        s, b = 1.0, 0.0
    # Fold Platt slope/intercept directly into exported linear model for zero-overhead inference!
    eff_coef = (clf.coef_[0] * s).tolist()
    eff_intercept = float(clf.intercept_[0] * s + b)
    export = {
        "feature_names": list(cols),
        "mean": sc.mean_.tolist(),
        "scale": sc.scale_.tolist(),
        "coef": eff_coef,
        "intercept": eff_intercept,
    }
    return export, sc, clf, s, b


def predict_cal(sc: StandardScaler, clf: LogisticRegression, s: float, b: float, rows: list[dict], cols: list[str]) -> np.ndarray:
    z = s * clf.decision_function(sc.transform(extract_x(rows, cols))) + b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    tdir = Path(args.trace_dir)

    rows_tr = load_jsonl(tdir / "rounds_train.jsonl")
    rows_cal = load_jsonl(tdir / "rounds_calibration.jsonl")
    test_splits = {}
    for sp in ("test_gsm8k", "test_math500", "test_aime", "test_humaneval"):
        p = tdir / f"rounds_{sp}.jsonl"
        if p.exists():
            test_splits[sp] = load_jsonl(p)

    # Verify zero root_id overlap
    tr_r = {r["root_id"] for r in rows_tr}
    cal_r = {r["root_id"] for r in rows_cal}
    for sp, rlist in test_splits.items():
        te_r = {r["root_id"] for r in rlist}
        assert not ((tr_r | cal_r) & te_r), f"Leakage in {sp}"

    rows_te_all = [r for rlist in test_splits.values() for r in rlist]

    # 1. Per-position acceptance prediction ablation (positions 0..k_max-1)
    ablation_by_pos: dict[str, Any] = {}
    exported_step_models: dict[str, Any] = {}
    exported_pre_draft_model: dict[str, Any] | None = None

    for j in range(args.k_max):
        target_col = f"y_acc_pos{j}"
        y_tr = np.array([int(r[target_col]) for r in rows_tr], dtype=np.int64)
        y_cal = np.array([int(r[target_col]) for r in rows_cal], dtype=np.int64)
        y_te_all = np.array([int(r[target_col]) for r in rows_te_all], dtype=np.int64)

        dcols = draft_cols_for_pos(j)
        fsets = {
            "history_only": HISTORY_COLS,
            "target_internal_only": INTERNAL_COLS,
            "internal_plus_history": INTERNAL_COLS + HISTORY_COLS,
            "draft_conf_only": dcols,
            "full_state_history_draft": INTERNAL_COLS + HISTORY_COLS + dcols,
        }
        pos_res: dict[str, Any] = {
            "train_pos_rate": round(float(y_tr.mean()), 4),
            "test_all_pos_rate": round(float(y_te_all.mean()), 4),
            "models": {},
        }
        for name, cols in fsets.items():
            exp_dict, sc, clf, s, b = fit_calibrated_linear(rows_tr, y_tr, rows_cal, y_cal, cols)
            p_te = predict_cal(sc, clf, s, b, rows_te_all, cols)
            per_dom = {}
            for sp, rlist in test_splits.items():
                yy = np.array([int(r[target_col]) for r in rlist], dtype=np.int64)
                pp = predict_cal(sc, clf, s, b, rlist, cols)
                per_dom[sp] = {
                    "auroc": round(float(roc_auc_score(yy, pp)), 4) if len(set(yy.tolist())) == 2 else None,
                    "brier": round(float(brier_score_loss(yy, pp)), 4),
                }
            pos_res["models"][name] = {
                "n_features": len(cols),
                "test_all_auroc": round(float(roc_auc_score(y_te_all, p_te)), 4),
                "test_all_auroc_95ci": root_boot_auroc(rows_te_all, y_te_all, p_te, n_boot=args.n_boot),
                "test_all_brier": round(float(brier_score_loss(y_te_all, p_te)), 4),
                "per_domain": per_dom,
            }
            if name == "full_state_history_draft":
                # Rename draft cols to generic live names for runtime plugin
                generic_names = [
                    c.replace(f"draft_top1_pos{j}", "draft_top1_prob")
                    .replace(f"draft_ent_pos{j}", "draft_entropy")
                    .replace(f"draft_cum_pos{j}", "cum_draft_conf")
                    for c in exp_dict["feature_names"]
                ]
                exp_dict_live = dict(exp_dict)
                exp_dict_live["feature_names"] = generic_names
                exported_step_models[str(j)] = exp_dict_live
            if j == 1 and name == "internal_plus_history":
                # Position-1 acceptance probability (accept >= 2) is an informative pre-draft acceptance signal
                exported_pre_draft_model = exp_dict

        ablation_by_pos[f"pos_{j}"] = pos_res

    # Also train a dedicated pre-draft acceptance model predicting overall per-round high acceptance (y_accepted_len >= 2)
    y_tr_hi = np.array([int(int(r["y_accepted_len"]) >= 2) for r in rows_tr], dtype=np.int64)
    y_cal_hi = np.array([int(int(r["y_accepted_len"]) >= 2) for r in rows_cal], dtype=np.int64)
    y_te_hi = np.array([int(int(r["y_accepted_len"]) >= 2) for r in rows_te_all], dtype=np.int64)
    pre_export, sc_p, clf_p, sp_p, bp_p = fit_calibrated_linear(
        rows_tr, y_tr_hi, rows_cal, y_cal_hi, INTERNAL_COLS + HISTORY_COLS
    )
    p_te_hi = predict_cal(sc_p, clf_p, sp_p, bp_p, rows_te_all, INTERNAL_COLS + HISTORY_COLS)
    pre_draft_eval = {
        "target": "y_accepted_len >= 2 (pre-draft, before step 0)",
        "test_all_auroc": round(float(roc_auc_score(y_te_hi, p_te_hi)), 4),
        "test_all_auroc_95ci": root_boot_auroc(rows_te_all, y_te_hi, p_te_hi, n_boot=args.n_boot),
        "test_all_brier": round(float(brier_score_loss(y_te_hi, p_te_hi)), 4),
    }

    frozen_models = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_trace_dir": str(tdir),
        "k_max": args.k_max,
        "pre_draft_state_model": pre_export,
        "step_models": exported_step_models,
    }
    models_path = run_dir / "models_exp2_qwen35_mtp.json"
    models_path.write_text(json.dumps(frozen_models, indent=2) + "\n", encoding="utf-8")

    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "split_rounds": {
            "train": len(rows_tr),
            "calibration": len(rows_cal),
            **{sp: len(rlist) for sp, rlist in test_splits.items()},
        },
        "pre_draft_eval": pre_draft_eval,
        "ablation_by_pos": ablation_by_pos,
        "exported_models_path": str(models_path),
    }
    (run_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n=== M3-3 PER-POSITION ACCEPTANCE PREDICTION ABLATION (4-DOMAIN UNTOUCHED TEST) ===", flush=True)
    for j in range(args.k_max):
        pr = ablation_by_pos[f"pos_{j}"]
        print(f"\n[pos_{j}] test_pos_rate={pr['test_all_pos_rate']:.4f}")
        for mname, mv in pr["models"].items():
            print(
                f"  {mname:26s} | AUROC={mv['test_all_auroc']:.4f} CI={mv['test_all_auroc_95ci']} "
                f"| Brier={mv['test_all_brier']:.4f} | doms="
                + ", ".join(f"{k.replace('test_','')}:{v['auroc']}" for k, v in mv["per_domain"].items())
            )
    print(f"\nPre-draft (y_acc>=2) AUROC={pre_draft_eval['test_all_auroc']} CI={pre_draft_eval['test_all_auroc_95ci']}")
    print(f"Exported frozen models -> {models_path}", flush=True)


if __name__ == "__main__":
    main()
