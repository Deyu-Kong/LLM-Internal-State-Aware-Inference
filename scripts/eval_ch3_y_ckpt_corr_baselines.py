#!/usr/bin/env python3
"""M2.5 Batch 2A (CH3-P1-03): Clean same-target (`y_ckpt_corr`) strong baseline comparison.

Evaluates all non-Ch2 strong baselines strictly on the SAME checkpoint-level supervision target
`y_ckpt_corr` (using identical train -> calibration Platt scaling -> untouched test splits,
1,000x root-level cluster bootstrap 95% CIs, within-root AUROC, and Brier score):
  - length_pos_only: [thinking_token_pos, ckpt_idx, abs_token_pos, prompt_len]
  - output_entropy_only: [out_token_entropy, out_top1_prob]
  - len_plus_out_ent: [thinking_token_pos, ckpt_idx, out_token_entropy, out_top1_prob]
  - ch1_plan_c_pure: Plan C (KV norm + Drift + Cache Sim, no attention entropy, no length)
  - ch1_plan_c_plus_len: Plan C + [thinking_token_pos, ckpt_idx]
  - ch1_all4_plus_len: All 4 Ch1 signals + [thinking_token_pos, ckpt_idx]

Optionally merges parameter-matched Hidden-State MLP (`y_ckpt_corr`) and Channel 2 (`y_ckpt_corr`)
metrics into one unified apples-to-apples JSON artifact.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import random

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from state_inference.thinking.parsing import answers_equivalent


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--sig-base", default="results/runs/ch3-m1-signals")
    p.add_argument("--rollout-base", default="results/runs/ch3-m1-rollouts/m1-full-qwen35-9b-001")
    p.add_argument("--train-sig-name", default="m1-sig-qwen35-9b-train-001")
    p.add_argument("--cal-sig-name", default="m1-sig-qwen35-9b-calibration-001")
    p.add_argument(
        "--test-specs",
        nargs="+",
        default=[
            "test_gsm8k:m1-sig-qwen35-9b-test_gsm8k-001",
            "test_math500:m1-sig-qwen35-9b-test_math500-002",
            "test_aime:m1-sig-qwen35-9b-test_aime-001",
        ],
    )
    p.add_argument("--hidden-dir", default="results/runs/ch3-m25-audit")
    p.add_argument("--hidden-prefix", default="m25-hidden-ckptcorr-qwen35")
    p.add_argument("--hidden-suffix", default="003")
    p.add_argument("--rigor-audit-json", default="results/runs/ch3-m25-audit/m25-rigor-audit-qwen35-001/result.json")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def load_ckpt_corr_map(rollout_dir: Path) -> dict[tuple[str, int, int], int]:
    out: dict[tuple[str, int, int], int] = {}
    for line in (rollout_dir / "checkpoint_labels.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        ref = r.get("reference_answer")
        for c in r.get("checkpoints") or []:
            out[(r["sample_id"], int(r["trace_idx"]), int(c["thinking_token_pos"]))] = int(
                answers_equivalent(c.get("probe_answer"), ref)
            )
    return out


def load_split(sig_dir: Path, rollout_dir: Path) -> tuple[list[dict], np.ndarray]:
    rows = [
        json.loads(l)
        for l in (sig_dir / "checkpoint_features.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    cmap = load_ckpt_corr_map(rollout_dir)
    y = np.array(
        [cmap[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in rows],
        dtype=np.int64,
    )
    return rows, y


def detect_layers(rows: list[dict]) -> list[int]:
    layers = set()
    for k in rows[0]:
        if k.startswith("L") and "_k_norm_rel" in k:
            layers.add(int(k.split("_", 1)[0][1:]))
    return sorted(layers)


def build_feature_sets(layers: list[int]) -> dict[str, list[str]]:
    attn = [f"L{l}_{m}" for l in layers for m in ("attn_entropy_mean", "attn_entropy_min", "attn_entropy_p90")]
    kv = [f"L{l}_{m}" for l in layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
    drift = [f"L{l}_{m}" for l in layers for m in ("depth_drift", "step_drift")]
    sim = [f"L{l}_cache_sim_max" for l in layers]
    plan_c = kv + drift + sim
    return {
        "length_pos_only": ["thinking_token_pos", "ckpt_idx", "abs_token_pos", "prompt_len"],
        "output_entropy_only": ["out_token_entropy", "out_top1_prob"],
        "len_plus_out_ent": ["thinking_token_pos", "ckpt_idx", "out_token_entropy", "out_top1_prob"],
        "ch1_plan_c_pure": plan_c,
        "ch1_plan_c_plus_len": plan_c + ["thinking_token_pos", "ckpt_idx"],
        "ch1_all4_plus_len": attn + plan_c + ["thinking_token_pos", "ckpt_idx"],
    }


def extract_x(rows: list[dict], cols: list[str]) -> np.ndarray:
    x = np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64)
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def fit_positive_platt(logits_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits_cal.reshape(-1, 1), y_cal)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if slope <= 0.0:
        return 1.0, 0.0
    return slope, intercept


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def within_root_auroc(rows: list[dict], y: np.ndarray, scores: np.ndarray) -> tuple[float | None, int]:
    by_root: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_root[r["root_id"]].append(idx)
    vals = []
    for idxs in by_root.values():
        yy = y[idxs]
        if len(set(yy.tolist())) < 2:
            continue
        vals.append(float(roc_auc_score(yy, scores[idxs])))
    return (round(float(np.mean(vals)), 4), len(vals)) if vals else (None, 0)


def root_bootstrap_auroc_ci(
    rows: list[dict], y: np.ndarray, scores: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> list[float] | None:
    by_root: dict[str, list[int]] = defaultdict(list)
    for idx, r in enumerate(rows):
        by_root[r["root_id"]].append(idx)
    roots = list(by_root.keys())
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        picked = [rng.choice(roots) for _ in range(len(roots))]
        idxs = [i for rt in picked for i in by_root[rt]]
        yy = y[idxs]
        if len(set(yy.tolist())) < 2:
            continue
        vals.append(float(roc_auc_score(yy, scores[idxs])))
    if len(vals) < 50:
        return None
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]


def main() -> None:
    args = parse_args()
    sig_base = Path(args.sig_base)
    rollout_base = Path(args.rollout_base)

    rows_tr, y_tr = load_split(sig_base / args.train_sig_name, rollout_base / "train")
    rows_cal, y_cal = load_split(sig_base / args.cal_sig_name, rollout_base / "calibration")
    layers = detect_layers(rows_tr)
    fsets = build_feature_sets(layers)

    test_data = {}
    for spec in args.test_specs:
        split_name, sig_name = spec.split(":", 1)
        rows_te, y_te = load_split(sig_base / sig_name, rollout_base / split_name)
        assert not ({r["root_id"] for r in rows_tr} & {r["root_id"] for r in rows_te}), f"Leakage in {split_name}"
        test_data[split_name] = (rows_te, y_te)

    # Fit linear baselines once on train -> calibrate on calibration -> evaluate on every test split
    results: dict[str, dict] = {sp: {} for sp in test_data}
    for name, cols in fsets.items():
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(extract_x(rows_tr, cols))
        x_cal = scaler.transform(extract_x(rows_cal, cols))
        clf = LogisticRegression(C=1.0, max_iter=500, solver="lbfgs")
        clf.fit(x_tr, y_tr)
        cal_logits = clf.decision_function(x_cal)
        slope, intercept = fit_positive_platt(cal_logits, y_cal)

        for sp, (rows_te, y_te) in test_data.items():
            x_te = scaler.transform(extract_x(rows_te, cols))
            te_logits = clf.decision_function(x_te)
            te_probs = sigmoid(slope * te_logits + intercept)
            w_rt, n_rt = within_root_auroc(rows_te, y_te, te_probs)
            results[sp][name] = {
                "n_features": len(cols),
                "auroc": round(float(roc_auc_score(y_te, te_probs)), 4),
                "auroc_95ci": root_bootstrap_auroc_ci(rows_te, y_te, te_probs, n_boot=args.n_boot, seed=42),
                "auprc": round(float(average_precision_score(y_te, te_probs)), 4),
                "within_root_auroc": w_rt,
                "within_root_groups": n_rt,
                "brier_cal": round(float(brier_score_loss(y_te, te_probs)), 4),
            }

    # Merge parameter-matched Hidden-State MLP (y_ckpt_corr) and Channel 2 (y_ckpt_corr)
    hdir = Path(args.hidden_dir)
    for sp in test_data:
        hpath = hdir / f"{args.hidden_prefix}-{sp}-{args.hidden_suffix}" / "result.json"
        if hpath.exists():
            hd = json.loads(hpath.read_text(encoding="utf-8"))
            results[sp]["hidden_state_mlp_param_matched"] = {
                "trainable_params": hd["trainable_params"],
                "single_model_mean_auroc": hd["mean_auroc"],
                "single_model_std_auroc": hd["std_auroc"],
                "single_model_within_root_auroc": hd.get("mean_within_root_auroc"),
                "single_model_brier_cal": hd["mean_brier_cal"],
                "ensemble_auroc": hd.get("ensemble_auroc"),
                "ensemble_auroc_95ci": hd.get("ensemble_auroc_95ci"),
                "ensemble_within_root_auroc": hd.get("ensemble_within_root_auroc"),
                "ensemble_within_root_groups": hd.get("ensemble_within_root_groups"),
                "ensemble_brier_cal": hd.get("ensemble_brier_cal"),
            }

    rpath = Path(args.rigor_audit_json)
    if rpath.exists():
        ra = json.loads(rpath.read_text(encoding="utf-8"))
        for sp in test_data:
            if sp in ra.get("splits", {}):
                ch2 = ra["splits"][sp]["channel2_discrimination"]
                results[sp]["channel2_active_kv_probe"] = ch2

    out_dir = Path(args.output_dir) / args.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": "y_ckpt_corr",
        "layers_detected": layers,
        "train_checkpoints": len(rows_tr),
        "cal_checkpoints": len(rows_cal),
        "splits": results,
    }
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== SAME-TARGET (`y_ckpt_corr`) BASELINE LADDER ===", flush=True)
    for sp, tab in results.items():
        print(f"\n[{sp}]")
        for mname, mv in tab.items():
            if mname == "hidden_state_mlp_param_matched":
                print(
                    f"  {mname:32s} | 1-model={mv['single_model_mean_auroc']:.4f}±{mv['single_model_std_auroc']:.4f} "
                    f"| Ens={mv['ensemble_auroc']:.4f} CI={mv['ensemble_auroc_95ci']} "
                    f"| wRt={mv['ensemble_within_root_auroc']} | Brier={mv['ensemble_brier_cal']:.4f}"
                )
            elif mname == "channel2_active_kv_probe":
                s1 = mv["single_model_3seed_mean"]
                en = mv["ensemble_3seed"]
                print(
                    f"  {mname:32s} | 1-model={s1['auroc_mean']:.4f}±{s1['auroc_std']:.4f} "
                    f"| Ens={en['auroc']:.4f} CI={en['auroc_95ci']} "
                    f"| wRt={en['within_root_auroc']} | Brier={en['brier_cal']:.4f}"
                )
            else:
                print(
                    f"  {mname:32s} | AUROC={mv['auroc']:.4f} CI={mv['auroc_95ci']} "
                    f"| wRt={mv['within_root_auroc']} | Brier={mv['brier_cal']:.4f}"
                )
    print(f"\nSaved -> {out_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
