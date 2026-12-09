#!/usr/bin/env python3
"""M1 Step 4B-2: Train Channel 2 Bypass-Isolated Active KV Probe (3 seeds) & evaluate Dual-Gate fusion.

Trains Gated Q/K/V LoRA + learnable probe embedding + MLP head ONLY on full-attention
anchor layers (e.g. 8 layers in Qwen3.5-9B), with:
- Strict train -> calibration (checkpoint selection + Platt scaling) -> untouched test protocol;
- Post-training bit-exact zero-perturbation audit (`max_abs_logits_diff == 0.0` with non-zero LoRA);
- Single-checkpoint active probe latency measurement;
- Direct Dual-Gate fusion & erroneous-trajectory interception analysis combining Channel 1 (Plan C)
  and Channel 2 on untouched test benchmarks.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from state_inference.kv_probe.hybrid_active_probe import HybridActiveKVProbe
from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), required=True)
    p.add_argument("--train-rollout-dir", required=True)
    p.add_argument("--cal-rollout-dir", required=True)
    p.add_argument("--train-sig-dir", required=True)
    p.add_argument("--cal-sig-dir", required=True)
    p.add_argument(
        "--test-specs",
        nargs="+",
        required=True,
        help="One or more name:rollout_dir:sig_dir:completed_only(0|1) specs",
    )
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--allow-any-gpu", action="store_true")
    p.add_argument("--min-free-mib", type=int, default=25000)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--test-max-seq-len", type=int, default=9216)
    p.add_argument("--completed-only-train", action="store_true")
    p.add_argument("--truncate-train", action="store_true", help="Truncate long train/cal sequences to max_seq_len instead of skipping")
    p.add_argument("--target-mode", choices=("trace_corr", "ckpt_corr"), default="trace_corr")
    p.add_argument("--select-by", choices=("cal_loss", "cal_auroc"), default="cal_loss")
    p.add_argument("--cache-kv-cpu", action="store_true", help="Pre-cache frozen train/cal full-attn KV in CPU RAM once")
    p.add_argument("--eval-from-dir", default=None, help="Load trained seed_{seed}_probe.pt checkpoints from this dir and skip training")
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument("--output-dir", default="results/runs/ch3-m1-step4b")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def load_model_and_tokenizer(model_path: str):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "")
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "trust_remote_code": False}
    if model_type in ("qwen3_5", "gemma4"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model = model.to("cuda:0")
    model.eval()
    return model, tokenizer


def build_trace_items(
    rollout_dir: Path,
    tokenizer,
    model_family: str,
    *,
    max_seq_len: int,
    completed_only: bool,
    target_mode: str = "trace_corr",
    truncate_overlength: bool = False,
) -> list[dict]:
    traces = load_jsonl(rollout_dir / "traces.jsonl")
    labels = load_jsonl(rollout_dir / "checkpoint_labels.jsonl")
    tmap = {(t["sample_id"], t["trace_idx"]): t for t in traces}
    start_tag, _ = default_thinking_tags(model_family)

    items = []
    for lb in labels:
        if completed_only and not lb.get("has_end_tag"):
            continue
        ckpts = lb.get("checkpoints") or []
        if not ckpts:
            continue
        tr = tmap[(lb["sample_id"], lb["trace_idx"])]
        prompt_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
        if not tr["prompt_started_thinking"]:
            prompt_ids = prompt_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
        think_ids = tokenizer.encode(tr["thinking_text"], add_special_tokens=False)
        full_ids = prompt_ids + think_ids
        if len(full_ids) > max_seq_len:
            if truncate_overlength:
                full_ids = full_ids[:max_seq_len]
            else:
                continue

        prompt_len = len(prompt_ids)
        prefix_lens = []
        valid_ckpts = []
        for c in ckpts:
            p_len = prompt_len + int(c["thinking_token_pos"])
            if 1 <= p_len <= len(full_ids):
                prefix_lens.append(p_len)
                valid_ckpts.append(c)
        if not prefix_lens:
            continue
        ref_ans = lb.get("reference_answer")
        if target_mode == "ckpt_corr":
            y_targets = [int(answers_equivalent(c.get("probe_answer"), ref_ans)) for c in valid_ckpts]
        else:
            y_targets = [int(c["y_corr"]) for c in valid_ckpts]
        items.append(
            {
                "sample_id": lb["sample_id"],
                "root_id": lb["root_id"],
                "dataset": lb["dataset"],
                "level": lb["level"],
                "trace_idx": lb["trace_idx"],
                "input_ids": full_ids,
                "prefix_lens": prefix_lens,
                "thinking_positions": [int(c["thinking_token_pos"]) for c in valid_ckpts],
                "y_corr": y_targets,
                "y_red_self": [int(c["y_red_self"]) for c in valid_ckpts],
                "y_red_safe": [int(c["y_red_safe"]) for c in valid_ckpts],
            }
        )
    return items


def reset_probe_parameters(probe: HybridActiveKVProbe, seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    with torch.no_grad():
        probe.probe_embedding.normal_(std=0.02)
        for m in probe._lora_modules:
            nn.init.kaiming_uniform_(m.lora_a, a=math.sqrt(5))
            nn.init.zeros_(m.lora_b)
        for mod in probe.head.modules():
            if isinstance(mod, nn.Linear):
                nn.init.kaiming_uniform_(mod.weight, a=math.sqrt(5))
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.LayerNorm):
                nn.init.ones_(mod.weight)
                nn.init.zeros_(mod.bias)


def fit_positive_platt(logits_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    if len(set(y_cal.tolist())) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits_cal.reshape(-1, 1), y_cal)
    s, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (s, b) if s > 0 else (1.0, 0.0)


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


def eval_scores(meta_rows: list[dict], scores: np.ndarray, probs_cal: np.ndarray, y: np.ndarray, seed: int = 42) -> dict:
    auroc = float(roc_auc_score(y, scores)) if len(set(y.tolist())) == 2 else None
    auprc = float(average_precision_score(y, scores)) if len(set(y.tolist())) == 2 else None

    # Within-root AUROC (mixed correct/incorrect questions)
    by_root: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(meta_rows):
        by_root[r["root_id"]].append(i)
    w_aucs = []
    for idxs in by_root.values():
        ys = y[idxs]
        if len(set(ys.tolist())) == 2:
            w_aucs.append(float(roc_auc_score(ys, scores[idxs])))
    w_root = float(np.mean(w_aucs)) if w_aucs else None

    # Root bootstrap 95% CI
    roots = sorted(by_root.keys())
    ci = None
    if len(roots) >= 5:
        rng = random.Random(seed)
        vals = []
        for _ in range(500):
            picked = [rng.choice(roots) for _ in range(len(roots))]
            idxs = [i for rt in picked for i in by_root[rt]]
            ys = y[idxs]
            if len(set(ys.tolist())) == 2:
                vals.append(float(roc_auc_score(ys, scores[idxs])))
        if len(vals) >= 50:
            vals.sort()
            ci = [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)]

    return {
        "auroc": round(auroc, 4) if auroc is not None else None,
        "auroc_95ci": ci,
        "auprc": round(auprc, 4) if auprc is not None else None,
        "within_root_auroc": round(w_root, 4) if w_root is not None else None,
        "within_root_groups": len(w_aucs),
        "brier_cal": round(float(brier_score_loss(y, probs_cal)), 4),
        "ece_cal": round(compute_ece(y, probs_cal), 4),
    }


@torch.no_grad()
def precache_kv_on_cpu(probe: HybridActiveKVProbe, items: list[dict], label: str) -> list:
    probe.eval()
    cached = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
        fkv_cpu = probe.capture_full_attn_kv(inp).to("cpu")
        cached.append(fkv_cpu)
        if i % 50 == 0 or i == len(items):
            print(f"  [KV pre-cache {label}] {i}/{len(items)} traces ({time.perf_counter() - t0:.1f}s)", flush=True)
    return cached


@torch.no_grad()
def predict_items(
    probe: HybridActiveKVProbe,
    items: list[dict],
    cached_kvs: list | None = None,
) -> tuple[np.ndarray, list[dict]]:
    probe.eval()
    all_logits = []
    meta = []
    for i, it in enumerate(items):
        if cached_kvs is not None:
            fkv = cached_kvs[i].to("cuda:0")
        else:
            inp = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
            fkv = probe.capture_full_attn_kv(inp)
        logits = probe.forward_from_kv(fkv, it["prefix_lens"]).cpu().numpy()
        del fkv
        all_logits.append(logits)
        for pos, yc, yr, ys in zip(it["thinking_positions"], it["y_corr"], it["y_red_self"], it["y_red_safe"]):
            meta.append(
                {
                    "sample_id": it["sample_id"],
                    "root_id": it["root_id"],
                    "trace_idx": it["trace_idx"],
                    "thinking_token_pos": pos,
                    "y_corr": yc,
                    "y_red_self": yr,
                    "y_red_safe": ys,
                }
            )
    return np.concatenate(all_logits, axis=0), meta


@torch.no_grad()
def predict_items_multi_seed(
    probe: HybridActiveKVProbe,
    items: list[dict],
    seed_states: dict[int, dict[str, torch.Tensor]],
    label: str,
) -> tuple[dict[int, np.ndarray], list[dict]]:
    """Capture each test trace's frozen KV ONCE on GPU and score all seeds in-place."""
    probe.eval()
    per_seed_chunks: dict[int, list[np.ndarray]] = {s: [] for s in seed_states}
    meta = []
    t0 = time.perf_counter()
    for i, it in enumerate(items, 1):
        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
        fkv = probe.capture_full_attn_kv(inp)
        for s, st in seed_states.items():
            probe.load_state_dict_trainable(st)
            logits = probe.forward_from_kv(fkv, it["prefix_lens"]).cpu().numpy()
            per_seed_chunks[s].append(logits)
        del fkv
        for pos, yc, yr, ys in zip(it["thinking_positions"], it["y_corr"], it["y_red_self"], it["y_red_safe"]):
            meta.append(
                {
                    "sample_id": it["sample_id"],
                    "root_id": it["root_id"],
                    "trace_idx": it["trace_idx"],
                    "thinking_token_pos": pos,
                    "y_corr": yc,
                    "y_red_self": yr,
                    "y_red_safe": ys,
                }
            )
        if i % 50 == 0 or i == len(items):
            print(f"  [Test eval {label}] {i}/{len(items)} traces ({time.perf_counter() - t0:.1f}s)", flush=True)
    return {s: np.concatenate(chunks, axis=0) for s, chunks in per_seed_chunks.items()}, meta


def fit_plan_c_channel1_probs(
    train_sig_dir: Path,
    cal_sig_dir: Path,
    test_sig_dir: Path,
    *,
    completed_only_train: bool,
    completed_only_test: bool,
) -> tuple[dict[tuple, float], dict[tuple, float], float]:
    """Fit Plan C Channel 1 (no attn entropy + position) for y_red_self and return cal & test prob maps."""
    tr = load_jsonl(train_sig_dir / "checkpoint_features.jsonl")
    cal = load_jsonl(cal_sig_dir / "checkpoint_features.jsonl")
    te = load_jsonl(test_sig_dir / "checkpoint_features.jsonl")
    if completed_only_train:
        tr = [r for r in tr if r.get("has_end_tag")]
        cal = [r for r in cal if r.get("has_end_tag")]
    if completed_only_test:
        te = [r for r in te if r.get("has_end_tag")]

    layers = sorted({int(k.split("_", 1)[0][1:]) for k in tr[0] if k.startswith("L") and "_depth_drift" in k})
    cols = (
        [f"L{l}_{m}" for l in layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean", "depth_drift", "step_drift", "cache_sim_max")]
        + ["thinking_token_pos", "ckpt_idx"]
    )

    def _mat(rows):
        x = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64))
        y = np.array([int(r["y_red_self"]) for r in rows], dtype=np.int64)
        return x, y

    x_tr, y_tr = _mat(tr)
    x_cal, y_cal = _mat(cal)
    x_te, _ = _mat(te)

    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(sc.fit_transform(x_tr), y_tr)
    p_cal_raw = clf.predict_proba(sc.transform(x_cal))[:, 1]
    p_te_raw = clf.predict_proba(sc.transform(x_te))[:, 1]

    # Calibrate on cal split
    eps = 1e-6
    cal_logits = np.log(np.clip(p_cal_raw, eps, 1 - eps) / np.clip(1 - p_cal_raw, eps, 1 - eps))
    te_logits = np.log(np.clip(p_te_raw, eps, 1 - eps) / np.clip(1 - p_te_raw, eps, 1 - eps))
    s, b = fit_positive_platt(cal_logits, y_cal)
    p_cal = sigmoid(s * cal_logits + b)
    p_te = sigmoid(s * te_logits + b)

    # Pick operating threshold tau1 on calibration (median positive / 0.70 quantile target)
    tau1 = float(np.quantile(p_cal, 0.55))
    cal_map = {(r["sample_id"], r["trace_idx"], int(r["thinking_token_pos"])): float(p) for r, p in zip(cal, p_cal)}
    te_map = {(r["sample_id"], r["trace_idx"], int(r["thinking_token_pos"])): float(p) for r, p in zip(te, p_te)}
    return cal_map, te_map, tau1


def evaluate_dual_gate_fusion(
    cal_meta: list[dict],
    cal_p_ch2: np.ndarray,
    cal_ch1_map: dict[tuple, float],
    te_meta: list[dict],
    te_p_ch2: np.ndarray,
    te_ch1_map: dict[tuple, float],
    tau1: float,
) -> dict[str, Any]:
    """Quantify Channel 1 + Channel 2 Dual-Gate safe-stop AUROC and wrong-trajectory interception."""
    def _align(meta, p2, m1):
        p1_list, p2_list, yc_list, yr_list, ys_list = [], [], [], [], []
        for r, c2 in zip(meta, p2):
            key = (r["sample_id"], r["trace_idx"], int(r["thinking_token_pos"]))
            if key not in m1:
                continue
            p1_list.append(m1[key])
            p2_list.append(float(c2))
            yc_list.append(int(r["y_corr"]))
            yr_list.append(int(r["y_red_self"]))
            ys_list.append(int(r["y_red_safe"]))
        return (
            np.array(p1_list),
            np.array(p2_list),
            np.array(yc_list),
            np.array(yr_list),
            np.array(ys_list),
        )

    c_p1, c_p2, c_yc, _, c_ys = _align(cal_meta, cal_p_ch2, cal_ch1_map)
    t_p1, t_p2, t_yc, _, t_ys = _align(te_meta, te_p_ch2, te_ch1_map)
    if len(t_ys) == 0:
        return {"aligned_checkpoints": 0}

    # Multiplicative dual-gate score: P(safe_stop) = P(converged | Ch1) * P(correct | Ch2)
    t_prod = t_p1 * t_p2

    # Calibrate tau2 on calibration set at 30th percentile of Gate-1-triggered points (conservative interception)
    cal_g1 = c_p1 >= tau1
    tau2 = float(np.quantile(c_p2[cal_g1], 0.25)) if np.any(cal_g1) else 0.5

    g1_mask = t_p1 >= tau1
    n_g1 = int(g1_mask.sum())
    n_g1_wrong = int(((g1_mask) & (t_yc == 0)).sum())
    n_g1_right = int(((g1_mask) & (t_yc == 1)).sum())
    intercepted_mask = g1_mask & (t_p2 < tau2)
    n_intercept_wrong = int(((intercepted_mask) & (t_yc == 0)).sum())
    n_intercept_right = int(((intercepted_mask) & (t_yc == 1)).sum())

    ch1_safe_auc = float(roc_auc_score(t_ys, t_p1)) if len(set(t_ys.tolist())) == 2 else None
    ch2_safe_auc = float(roc_auc_score(t_ys, t_p2)) if len(set(t_ys.tolist())) == 2 else None
    dual_safe_auc = float(roc_auc_score(t_ys, t_prod)) if len(set(t_ys.tolist())) == 2 else None
    ch1_only_wrong_rate = (n_g1_wrong / n_g1) if n_g1 > 0 else 0.0
    dual_stop_mask = g1_mask & (t_p2 >= tau2)
    n_dual_stop = int(dual_stop_mask.sum())
    dual_wrong_rate = (int(((dual_stop_mask) & (t_yc == 0)).sum()) / n_dual_stop) if n_dual_stop > 0 else 0.0

    return {
        "aligned_checkpoints": int(len(t_ys)),
        "tau1_cal": round(tau1, 4),
        "tau2_cal": round(tau2, 4),
        "ch1_only_y_red_safe_auroc": round(ch1_safe_auc, 4) if ch1_safe_auc is not None else None,
        "ch2_only_y_red_safe_auroc": round(ch2_safe_auc, 4) if ch2_safe_auc is not None else None,
        "dual_gate_prod_y_red_safe_auroc": round(dual_safe_auc, 4) if dual_safe_auc is not None else None,
        "gate1_trigger_rate": round(n_g1 / len(t_ys), 4),
        "gate1_triggered_total": n_g1,
        "gate1_triggered_wrong": n_g1_wrong,
        "gate2_intercepted_wrong": n_intercept_wrong,
        "gate2_wrong_interception_recall": round(n_intercept_wrong / max(n_g1_wrong, 1), 4),
        "gate2_intercepted_right_false_alarm": n_intercept_right,
        "ch1_stop_error_rate": round(ch1_only_wrong_rate, 4),
        "dual_gate_stop_error_rate": round(dual_wrong_rate, 4),
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)

    allowed = (0, 1, 2, 3) if args.allow_any_gpu else (0, 1)
    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=allowed,
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    started = datetime.now(timezone.utc).isoformat()
    t_load0 = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model)
    load_seconds = time.perf_counter() - t_load0

    train_items = build_trace_items(
        Path(args.train_rollout_dir), tokenizer, args.model_family,
        max_seq_len=args.max_seq_len, completed_only=args.completed_only_train,
        target_mode=args.target_mode, truncate_overlength=args.truncate_train,
    )
    cal_items = build_trace_items(
        Path(args.cal_rollout_dir), tokenizer, args.model_family,
        max_seq_len=args.max_seq_len, completed_only=args.completed_only_train,
        target_mode=args.target_mode, truncate_overlength=args.truncate_train,
    )

    test_suites: list[dict] = []
    for raw in args.test_specs:
        name, rdir, sdir, comp = raw.split(":")
        t_items = build_trace_items(
            Path(rdir), tokenizer, args.model_family,
            max_seq_len=args.test_max_seq_len, completed_only=(comp == "1"),
            target_mode=args.target_mode,
        )
        test_suites.append(
            {
                "name": name,
                "rollout_dir": Path(rdir),
                "sig_dir": Path(sdir),
                "completed_only": comp == "1",
                "items": t_items,
            }
        )

    # Strict cross-split leakage guard
    r_tr = {x["root_id"] for x in train_items}
    r_cal = {x["root_id"] for x in cal_items}
    r_te = {x["root_id"] for ts in test_suites for x in ts["items"]}
    if (r_tr & r_cal) or ((r_tr | r_cal) & r_te):
        raise RuntimeError("Cross-split root_id leakage detected!")

    # Snapshot baseline logits on first 2 calibration traces BEFORE attaching gated LoRA
    audit_inputs = [torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0") for it in cal_items[:2]]
    base_audit_logits = []
    with torch.no_grad():
        for inp in audit_inputs:
            last_idx = torch.tensor([inp.shape[1] - 1], dtype=torch.long, device="cuda:0")
            try:
                base_audit_logits.append(model(input_ids=inp, use_cache=False, logits_to_keep=last_idx).logits.float().cpu())
            except TypeError:
                base_audit_logits.append(model(input_ids=inp, use_cache=False).logits[:, -1:, :].float().cpu())

    probe = HybridActiveKVProbe(model, rank=args.rank, alpha=args.alpha, head_dims=(128, 64))
    n_trainable = probe.trainable_param_count()

    # Compute class balance pos_weight on train checkpoints
    all_y_tr = [y for it in train_items for y in it["y_corr"]]
    n_pos = max(sum(all_y_tr), 1)
    n_neg = max(len(all_y_tr) - n_pos, 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device="cuda:0")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_kvs = None
    cal_kvs = None
    if args.cache_kv_cpu:
        if not args.eval_from_dir:
            train_kvs = precache_kv_on_cpu(probe, train_items, "train")
        cal_kvs = precache_kv_on_cpu(probe, cal_items, "cal")

    seed_results = []
    best_states: dict[int, dict[str, torch.Tensor]] = {}
    platt_params: dict[int, tuple[float, float]] = {}
    per_test_seed_probs: dict[str, list[np.ndarray]] = defaultdict(list)
    per_test_meta: dict[str, list[dict]] = {}
    cal_seed_probs: list[np.ndarray] = []
    cal_meta_ref: list[dict] = []

    t_train_all0 = time.perf_counter()
    for seed in args.seeds:
        if args.eval_from_dir:
            ckpt_path = Path(args.eval_from_dir) / f"seed_{seed}_probe.pt"
            print(f"=== [Channel 2] Evaluating saved checkpoint {ckpt_path} ===", flush=True)
            best_state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            probe.load_state_dict_trainable(best_state)
            best_cal_logits, cal_meta_ref = predict_items(probe, cal_items, cached_kvs=cal_kvs)
            cal_y_tmp = np.array([r["y_corr"] for r in cal_meta_ref], dtype=np.int64)
            with torch.no_grad():
                best_cal_loss = float(
                    criterion(
                        torch.tensor(best_cal_logits, dtype=torch.float32, device="cuda:0"),
                        torch.tensor(cal_y_tmp, dtype=torch.float32, device="cuda:0"),
                    ).item()
                )
        else:
            print(f"=== [Channel 2] Training seed={seed} ({len(train_items)} train traces, {n_trainable:,} params) ===", flush=True)
            reset_probe_parameters(probe, seed)
            opt = torch.optim.AdamW(probe.trainable_parameters(), lr=args.lr, weight_decay=args.weight_decay)
            total_steps = max(1, (len(train_items) * args.epochs + args.grad_accum - 1) // args.grad_accum)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

            rng = random.Random(seed)
            best_cal_loss = math.inf
            best_cal_score = -math.inf
            best_state = None
            best_cal_logits = None

            for ep in range(args.epochs):
                order = list(range(len(train_items)))
                rng.shuffle(order)
                probe.head.train()
                opt.zero_grad()
                ep_loss = 0.0
                for step_i, idx in enumerate(order, 1):
                    it = train_items[idx]
                    if train_kvs is not None:
                        fkv = train_kvs[idx].to("cuda:0")
                    else:
                        inp = torch.tensor([it["input_ids"]], dtype=torch.long, device="cuda:0")
                        fkv = probe.capture_full_attn_kv(inp)
                    logits = probe.forward_from_kv(fkv, it["prefix_lens"])
                    targets = torch.tensor(it["y_corr"], dtype=torch.float32, device="cuda:0")
                    loss = criterion(logits, targets) / args.grad_accum
                    loss.backward()
                    del fkv
                    ep_loss += float(loss.item()) * args.grad_accum
                    if step_i % args.grad_accum == 0 or step_i == len(order):
                        torch.nn.utils.clip_grad_norm_(probe.trainable_parameters(), 1.0)
                        opt.step()
                        sched.step()
                        opt.zero_grad()

                cal_logits, cal_meta = predict_items(probe, cal_items, cached_kvs=cal_kvs)
                cal_y = np.array([r["y_corr"] for r in cal_meta], dtype=np.int64)
                with torch.no_grad():
                    cal_loss = float(
                        criterion(
                            torch.tensor(cal_logits, dtype=torch.float32, device="cuda:0"),
                            torch.tensor(cal_y, dtype=torch.float32, device="cuda:0"),
                        ).item()
                    )
                cal_auc = float(roc_auc_score(cal_y, cal_logits)) if len(set(cal_y.tolist())) == 2 else 0.0
                print(f"  seed={seed} epoch={ep + 1}/{args.epochs} train_loss={ep_loss/len(order):.4f} cal_loss={cal_loss:.4f} cal_auroc={cal_auc:.4f}", flush=True)
                score = cal_auc if args.select_by == "cal_auroc" else -cal_loss
                if score > best_cal_score:
                    best_cal_score = score
                    best_cal_loss = cal_loss
                    best_state = probe.state_dict_trainable()
                    best_cal_logits = cal_logits
                    cal_meta_ref = cal_meta

            probe.load_state_dict_trainable(best_state)
            torch.save(best_state, run_dir / f"seed_{seed}_probe.pt")

        best_states[seed] = best_state
        cal_y = np.array([r["y_corr"] for r in cal_meta_ref], dtype=np.int64)
        slope, intercept = fit_positive_platt(best_cal_logits, cal_y)
        platt_params[seed] = (slope, intercept)
        cal_probs = sigmoid(slope * best_cal_logits + intercept)
        cal_seed_probs.append(cal_probs)

        seed_results.append(
            {
                "seed": seed,
                "best_cal_loss": round(best_cal_loss, 4),
                "platt_slope": round(slope, 4),
                "platt_intercept": round(intercept, 4),
                "cal_metrics": eval_scores(cal_meta_ref, best_cal_logits, cal_probs, cal_y, seed=seed),
                "test_metrics": {},
            }
        )

    # Free CPU KV cache before running single-pass multi-seed test evaluation
    if train_kvs is not None or cal_kvs is not None:
        del train_kvs, cal_kvs
        gc.collect()

    for ts in test_suites:
        tname = ts["name"]
        seed_logits_map, te_meta = predict_items_multi_seed(probe, ts["items"], best_states, tname)
        te_y = np.array([r["y_corr"] for r in te_meta], dtype=np.int64)
        per_test_meta[tname] = te_meta
        for s_rec in seed_results:
            seed = s_rec["seed"]
            slope, intercept = platt_params[seed]
            te_logits = seed_logits_map[seed]
            te_probs = sigmoid(slope * te_logits + intercept)
            per_test_seed_probs[tname].append(te_probs)
            s_rec["test_metrics"][tname] = eval_scores(te_meta, te_logits, te_probs, te_y, seed=seed)

    # Load last seed's trained weights for post-training zero-perturbation audit and latency measurement
    probe.load_state_dict_trainable(best_states[args.seeds[-1]])
    train_seconds = time.perf_counter() - t_train_all0

    # Post-training bit-exact zero-perturbation audit (with trained NON-ZERO LoRA attached!)
    lora_b_l1 = float(sum(m.lora_b.detach().abs().sum().item() for m in probe._lora_modules))
    max_zero_perturb_diff = 0.0
    with torch.no_grad():
        for inp, ref_l in zip(audit_inputs, base_audit_logits):
            last_idx = torch.tensor([inp.shape[1] - 1], dtype=torch.long, device="cuda:0")
            try:
                cur_l = model(input_ids=inp, use_cache=False, logits_to_keep=last_idx).logits.float().cpu()
            except TypeError:
                cur_l = model(input_ids=inp, use_cache=False).logits[:, -1:, :].float().cpu()
            max_zero_perturb_diff = max(max_zero_perturb_diff, float((ref_l - cur_l).abs().max().item()))

    # Measure single-checkpoint active probe query latency (ms) on cached KV
    probe_latencies_ms = []
    with torch.no_grad():
        sample_inp = audit_inputs[0]
        sample_fkv = probe.capture_full_attn_kv(sample_inp)
        _ = probe.forward_from_kv(sample_fkv, [sample_fkv.seq_len])  # warmup
        torch.cuda.synchronize()
        for _ in range(10):
            t0 = time.perf_counter()
            _ = probe.forward_from_kv(sample_fkv, [sample_fkv.seq_len])
            torch.cuda.synchronize()
            probe_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    # Aggregate 3-seed metrics + Dual-Gate fusion analysis on each test suite
    mean_cal_p2 = np.mean(np.stack(cal_seed_probs, axis=0), axis=0)
    (run_dir / "cal_predictions.jsonl").write_text(
        "\n".join(
            json.dumps({**r, "prob_cal_ch2": round(float(p), 6)})
            for r, p in zip(cal_meta_ref, mean_cal_p2)
        )
        + "\n",
        encoding="utf-8",
    )
    aggregate_tests = {}
    dual_gate_results = {}
    for ts in test_suites:
        tname = ts["name"]
        aucs = [s["test_metrics"][tname]["auroc"] for s in seed_results if s["test_metrics"][tname]["auroc"] is not None]
        wrs = [s["test_metrics"][tname]["within_root_auroc"] for s in seed_results if s["test_metrics"][tname]["within_root_auroc"] is not None]
        briers = [s["test_metrics"][tname]["brier_cal"] for s in seed_results]
        aggregate_tests[tname] = {
            "num_checkpoints": len(per_test_meta[tname]),
            "mean_auroc": round(float(np.mean(aucs)), 4) if aucs else None,
            "std_auroc": round(float(np.std(aucs)), 4) if aucs else None,
            "mean_within_root_auroc": round(float(np.mean(wrs)), 4) if wrs else None,
            "mean_brier_cal": round(float(np.mean(briers)), 4),
        }

        mean_te_p2 = np.mean(np.stack(per_test_seed_probs[tname], axis=0), axis=0)
        (run_dir / f"test_predictions_{tname}.jsonl").write_text(
            "\n".join(
                json.dumps({**r, "prob_cal_ch2": round(float(p), 6)})
                for r, p in zip(per_test_meta[tname], mean_te_p2)
            )
            + "\n",
            encoding="utf-8",
        )
        cal_m1, te_m1, tau1 = fit_plan_c_channel1_probs(
            Path(args.train_sig_dir),
            Path(args.cal_sig_dir),
            ts["sig_dir"],
            completed_only_train=args.completed_only_train,
            completed_only_test=ts["completed_only"],
        )
        dual_gate_results[tname] = evaluate_dual_gate_fusion(
            cal_meta_ref, mean_cal_p2, cal_m1, per_test_meta[tname], mean_te_p2, te_m1, tau1
        )

    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "model": args.model,
        "model_family": args.model_family,
        "gpu": gpu_info,
        "full_attn_layers": probe.full_attn_layers,
        "lora_rank": args.rank,
        "lora_alpha": args.alpha,
        "trainable_params": n_trainable,
        "load_seconds": round(load_seconds, 2),
        "train_eval_seconds": round(train_seconds, 2),
        "train_traces": len(train_items),
        "cal_traces": len(cal_items),
        "zero_perturbation_post_training": {
            "lora_b_l1_norm": round(lora_b_l1, 4),
            "max_abs_logits_diff": max_zero_perturb_diff,
            "passed": (lora_b_l1 > 0.0) and (max_zero_perturb_diff == 0.0),
        },
        "single_checkpoint_probe_latency_ms": {
            "mean": round(float(np.mean(probe_latencies_ms)), 3),
            "median": round(float(np.median(probe_latencies_ms)), 3),
            "seq_len_tested": int(sample_fkv.seq_len),
        },
        "aggregate_test_metrics": aggregate_tests,
        "dual_gate_fusion": dual_gate_results,
        "per_seed": seed_results,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "schema_version": 1,
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "git": git_state(),
        "environment": environment(),
        "args": vars(args),
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
