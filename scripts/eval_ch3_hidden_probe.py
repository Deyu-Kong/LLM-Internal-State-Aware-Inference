#!/usr/bin/env python3
"""M1 Step 4B-1: Parameter-matched Hidden-State readout head baseline (3 seeds).

Trains a frozen-backbone deep hidden-state MLP readout head matching the trainable parameter
budget of Channel 2 Active KV Probe, with strict train -> calibration (checkpoint selection +
Platt scaling) -> untouched test evaluation and root-level bootstrap CIs.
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
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--train-sig-dir", required=True)
    p.add_argument("--cal-sig-dir", required=True)
    p.add_argument("--test-sig-dir", required=True)
    p.add_argument("--target", choices=("y_corr", "y_red_self", "y_red_safe", "y_ckpt_corr"), default="y_corr")
    p.add_argument("--train-rollout-dir", default=None, help="Required when --target y_ckpt_corr")
    p.add_argument("--cal-rollout-dir", default=None, help="Required when --target y_ckpt_corr")
    p.add_argument("--test-rollout-dir", default=None, help="Required when --target y_ckpt_corr")
    p.add_argument("--completed-only", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=256, help="First hidden width (tune to match Ch2 params)")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--select-by", choices=("cal_loss", "cal_auroc"), default="cal_auroc")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", default="results/runs/ch3-m1-step4b")
    return p.parse_args()


def build_ckpt_corr_map(rollout_dir: Path) -> dict[tuple[str, int, int], int]:
    from state_inference.thinking.parsing import answers_equivalent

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


def load_hidden_and_meta(sig_dir: Path, *, target: str, completed_only: bool, rollout_dir: Path | None = None):
    feat_rows = [
        json.loads(l)
        for l in (sig_dir / "checkpoint_features.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    blob = torch.load(sig_dir / "checkpoint_hidden_states.pt", map_location="cpu", weights_only=False)
    h_all = blob["hidden_states"].float()
    if len(feat_rows) != h_all.shape[0]:
        raise RuntimeError(f"Mismatch between features ({len(feat_rows)}) and hidden_states ({h_all.shape[0]})")

    keep = [i for i, r in enumerate(feat_rows) if (not completed_only or r.get("has_end_tag"))]
    rows = [feat_rows[i] for i in keep]
    x = h_all[keep]
    if target == "y_ckpt_corr":
        if rollout_dir is None:
            raise ValueError("--*-rollout-dir is required for --target y_ckpt_corr")
        cmap = build_ckpt_corr_map(rollout_dir)
        y = np.array([cmap[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in rows], dtype=np.int64)
    else:
        y = np.array([int(r[target]) for r in rows], dtype=np.int64)
    return x, y, rows


class HiddenReadoutHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def fit_positive_platt(logits_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    if len(set(y_cal.tolist())) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits_cal.reshape(-1, 1), y_cal)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    return (slope, intercept) if slope > 0 else (1.0, 0.0)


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
        if not np.any(mask):
            continue
        ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def within_group_auroc(rows: list[dict], scores: np.ndarray, y: np.ndarray, key: str) -> tuple[float | None, int]:
    buckets: dict[Any, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        buckets[(r["sample_id"], r["trace_idx"]) if key == "trace" else r["root_id"]].append(i)
    aucs = []
    for idxs in buckets.values():
        ys = y[idxs]
        if len(set(ys.tolist())) < 2:
            continue
        aucs.append(float(roc_auc_score(ys, scores[idxs])))
    return (float(np.mean(aucs)), len(aucs)) if aucs else (None, 0)


def root_bootstrap_ci(rows: list[dict], scores: np.ndarray, y: np.ndarray, n_boot: int = 500, seed: int = 42):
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


def train_one_seed(
    x_tr: torch.Tensor,
    y_tr: np.ndarray,
    x_cal: torch.Tensor,
    y_cal: np.ndarray,
    x_te: torch.Tensor,
    args: argparse.Namespace,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    device = torch.device(args.device)
    model = HiddenReadoutHead(x_tr.shape[1], hidden_dim=args.hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    pos = max(int(y_tr.sum()), 1)
    neg = max(int(len(y_tr) - pos), 1)
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    ds = TensorDataset(x_tr, torch.tensor(y_tr, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    x_cal_d = x_cal.to(device)
    y_cal_t = torch.tensor(y_cal, dtype=torch.float32, device=device)

    best_score = -math.inf
    best_loss = math.inf
    best_state = None
    for _ in range(args.epochs):
        model.train()
        for bx, by in dl:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            cal_logits = model(x_cal_d)
            cal_loss = float(criterion(cal_logits, y_cal_t).item())
            cal_auc = float(roc_auc_score(y_cal, cal_logits.cpu().numpy())) if len(set(y_cal.tolist())) == 2 else 0.0
        score = cal_auc if args.select_by == "cal_auroc" else -cal_loss
        if score > best_score:
            best_score = score
            best_loss = cal_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        cal_logits_np = model(x_cal_d).cpu().numpy()
        te_logits_np = model(x_te.to(device)).cpu().numpy()
    return cal_logits_np, te_logits_np, n_params, best_loss


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)

    x_tr, y_tr, rows_tr = load_hidden_and_meta(
        Path(args.train_sig_dir),
        target=args.target,
        completed_only=args.completed_only,
        rollout_dir=Path(args.train_rollout_dir) if args.train_rollout_dir else None,
    )
    x_cal, y_cal, rows_cal = load_hidden_and_meta(
        Path(args.cal_sig_dir),
        target=args.target,
        completed_only=args.completed_only,
        rollout_dir=Path(args.cal_rollout_dir) if args.cal_rollout_dir else None,
    )
    x_te, y_te, rows_te = load_hidden_and_meta(
        Path(args.test_sig_dir),
        target=args.target,
        completed_only=args.completed_only,
        rollout_dir=Path(args.test_rollout_dir) if args.test_rollout_dir else None,
    )

    # Leakage check
    r_tr = {r["root_id"] for r in rows_tr}
    r_cal = {r["root_id"] for r in rows_cal}
    r_te = {r["root_id"] for r in rows_te}
    if (r_tr & r_cal) or ((r_tr | r_cal) & r_te):
        raise RuntimeError("Cross-split root_id leakage detected!")

    per_seed = []
    n_params = 0
    all_probs_te = []
    for seed in args.seeds:
        cal_logits, te_logits, n_params, best_cal_loss = train_one_seed(x_tr, y_tr, x_cal, y_cal, x_te, args, seed)
        slope, intercept = fit_positive_platt(cal_logits, y_cal)
        probs_te = sigmoid(slope * te_logits + intercept)
        all_probs_te.append(probs_te)

        auroc = float(roc_auc_score(y_te, te_logits)) if len(set(y_te.tolist())) == 2 else None
        auprc = float(average_precision_score(y_te, te_logits)) if len(set(y_te.tolist())) == 2 else None
        w_tr, n_tr = within_group_auroc(rows_te, te_logits, y_te, "trace")
        w_rt, n_rt = within_group_auroc(rows_te, te_logits, y_te, "root")
        ci = root_bootstrap_ci(rows_te, te_logits, y_te, seed=seed)
        per_seed.append(
            {
                "seed": seed,
                "best_cal_loss": round(best_cal_loss, 4),
                "auroc": round(auroc, 4) if auroc is not None else None,
                "auroc_95ci": ci,
                "auprc": round(auprc, 4) if auprc is not None else None,
                "within_trace_auroc": round(w_tr, 4) if w_tr is not None else None,
                "within_trace_groups": n_tr,
                "within_root_auroc": round(w_rt, 4) if w_rt is not None else None,
                "within_root_groups": n_rt,
                "brier_cal": round(float(brier_score_loss(y_te, probs_te)), 4),
                "ece_cal": round(compute_ece(y_te, probs_te), 4),
            }
        )

    # Save mean calibrated test predictions for downstream Dual-Gate fusion evaluation
    mean_probs = np.mean(np.stack(all_probs_te, axis=0), axis=0)
    pred_lines = []
    for r, yt, p in zip(rows_te, y_te, mean_probs):
        pred_lines.append(
            json.dumps(
                {
                    "sample_id": r["sample_id"],
                    "root_id": r["root_id"],
                    "trace_idx": r["trace_idx"],
                    "thinking_token_pos": r["thinking_token_pos"],
                    "y_true": int(yt),
                    "y_red_self": int(r["y_red_self"]),
                    "y_corr": int(r["y_corr"]),
                    "prob_cal": round(float(p), 6),
                }
            )
        )
    (run_dir / "test_predictions.jsonl").write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    ens_auroc = float(roc_auc_score(y_te, mean_probs)) if len(set(y_te.tolist())) == 2 else None
    ens_auprc = float(average_precision_score(y_te, mean_probs)) if len(set(y_te.tolist())) == 2 else None
    ens_w_rt, ens_n_rt = within_group_auroc(rows_te, mean_probs, y_te, "root")
    ens_ci = root_bootstrap_ci(rows_te, mean_probs, y_te, seed=42)
    aucs = [m["auroc"] for m in per_seed if m["auroc"] is not None]
    w_rts = [m["within_root_auroc"] for m in per_seed if m["within_root_auroc"] is not None]
    briers = [m["brier_cal"] for m in per_seed]
    summary = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "target": args.target,
        "completed_only": args.completed_only,
        "in_dim": int(x_tr.shape[1]),
        "hidden_dim": args.hidden_dim,
        "trainable_params": n_params,
        "split_sizes": {
            "train": len(rows_tr),
            "cal": len(rows_cal),
            "test": len(rows_te),
            "train_pos_rate": round(float(y_tr.mean()), 4),
            "test_pos_rate": round(float(y_te.mean()), 4),
        },
        "mean_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
        "std_auroc": round(float(np.std(aucs)), 4) if aucs else None,
        "mean_within_root_auroc": round(float(np.mean(w_rts)), 4) if w_rts else None,
        "mean_brier_cal": round(float(np.mean(briers)), 4),
        "ensemble_auroc": round(ens_auroc, 4) if ens_auroc is not None else None,
        "ensemble_auroc_95ci": ens_ci,
        "ensemble_auprc": round(ens_auprc, 4) if ens_auprc is not None else None,
        "ensemble_within_root_auroc": round(ens_w_rt, 4) if ens_w_rt is not None else None,
        "ensemble_within_root_groups": ens_n_rt,
        "ensemble_brier_cal": round(float(brier_score_loss(y_te, mean_probs)), 4),
        "per_seed": per_seed,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
