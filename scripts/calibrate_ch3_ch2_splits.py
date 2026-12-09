#!/usr/bin/env python3
"""Calibrate raw 3-seed Channel 2 logits strictly on `calibration` and emit calibrated JSONLs + metrics."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs").fit(logits.reshape(-1, 1), y)
    s, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (s, b) if s > 0 else (1.0, 0.0)


def eval_split(rows: list[dict], probs: np.ndarray, y_key: str) -> dict:
    y = np.array([int(r[y_key]) for r in rows], dtype=np.int64)
    auroc = float(roc_auc_score(y, probs)) if len(set(y.tolist())) == 2 else None
    auprc = float(average_precision_score(y, probs)) if len(set(y.tolist())) == 2 else None
    brier = float(brier_score_loss(y, probs))
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        by_root[r["root_id"]].append(i)
    w_aucs = [
        float(roc_auc_score(y[idxs], probs[idxs]))
        for idxs in by_root.values()
        if len(set(y[idxs].tolist())) == 2
    ]
    return {
        "n_ckpts": len(rows),
        "pos_rate": round(float(y.mean()), 4),
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "within_root_auroc": round(float(np.mean(w_aucs)), 4) if w_aucs else None,
        "within_root_groups": len(w_aucs),
        "brier_cal": round(brier, 4),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-dir", required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = p.parse_args()

    edir = Path(args.eval_dir)
    cal_rows = load_jsonl(edir / "raw_calibration.jsonl")
    y_cal = np.array([int(r["y_ckpt_corr"]) for r in cal_rows], dtype=np.int64)

    platt = {}
    for s in args.seeds:
        lg = np.array([float(r[f"logit_s{s}"]) for r in cal_rows], dtype=np.float64)
        platt[s] = fit_platt(lg, y_cal)

    summary = {"platt_params": {str(k): [round(v[0], 4), round(v[1], 4)] for k, v in platt.items()}, "splits": {}}
    for split in ["calibration", "test_gsm8k", "test_math500", "test_aime"]:
        rows = load_jsonl(edir / f"raw_{split}.jsonl")
        seed_probs = []
        per_seed_aucs = []
        y = np.array([int(r["y_ckpt_corr"]) for r in rows], dtype=np.int64)
        for s in args.seeds:
            lg = np.array([float(r[f"logit_s{s}"]) for r in rows], dtype=np.float64)
            sl, ic = platt[s]
            pr = sigmoid(sl * lg + ic)
            seed_probs.append(pr)
            if len(set(y.tolist())) == 2:
                per_seed_aucs.append(float(roc_auc_score(y, lg)))
        mean_p = np.mean(np.stack(seed_probs, axis=0), axis=0)
        out_rows = [{**r, "prob_cal_ch2": round(float(pr), 6)} for r, pr in zip(rows, mean_p)]
        (edir / f"cal_preds_{split}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in out_rows) + "\n", encoding="utf-8"
        )
        summary["splits"][split] = {
            "ensemble_y_ckpt_corr": eval_split(rows, mean_p, "y_ckpt_corr"),
            "per_seed_mean_auroc": round(float(np.mean(per_seed_aucs)), 4) if per_seed_aucs else None,
            "per_seed_std_auroc": round(float(np.std(per_seed_aucs)), 4) if per_seed_aucs else None,
        }

    (edir / "ch2_ckptcorr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
