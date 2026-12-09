#!/usr/bin/env python3
"""M2 (Exp-3): Dual-Gate Adaptive Early Stopping Evaluation Suite (Chapter 3, Section 3.4).

Evaluates exact checkpoint-verified early stopping across 100% of test traces
(GSM8K, MATH-500 overall + Level 1-5 stratified, AIME 24+25) with strict zero-leakage
calibration (fit Channel 1 & baselines on `train`, calibrate Platt scaling & select
SINGLE global operating thresholds strictly on `calibration`, evaluate untouched `test`).

Compares:
  1. Full CoT (Raw, no forced close at 8K cap)
  2. Full CoT + End-of-Budget Close (s1@8192 fair ceiling)
  3. s1 Static Budget Forcing (B in {256, 512, 1024, 2048, 4096})
  4. Output-Entropy Early Stopping (output-side baseline)
  5. DEER-Style Reflection-Anchor + Output-Entropy Early Stopping
  6. Channel 1 Only (Plan C: Drift + KV Norm + Cache Sim + Position, W in {1, 2})
  7. Channel 2 Only (periodic Active KV Probe at every checkpoint)
  8. Dual-Gate (Ours: Plan C G_red + On-Demand Channel 2 G_conf, Algorithm 2)

Also performs:
  - 3-way checkpoint granularity ablation (`fixed_stride_128`, `fixed_stride_256`,
    `paragraph_boundary`, `reflection_anchor`)
  - Gate-2 interception precision & trajectory recovery audit
  - MATH-500 Level 1-5 difficulty-stratified adaptive token allocation breakdown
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
from sklearn.preprocessing import StandardScaler

from state_inference.thinking.checkpoints import DEFAULT_REFLECTION_PATTERNS, build_checkpoint_trigger
from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), required=True)
    p.add_argument("--rollout-base", required=True, help="Base dir containing train/calibration/test_* rollouts")
    p.add_argument("--sig-train-dir", required=True)
    p.add_argument("--sig-cal-dir", required=True)
    p.add_argument(
        "--test-specs",
        nargs="+",
        required=True,
        help="List of split_name:sig_dir[:ch2_pred_jsonl] specs (ch2_pred_jsonl optional)",
    )
    p.add_argument("--cal-ch2-preds", default=None, help="Calibration Channel 2 predictions jsonl")
    p.add_argument("--ch2-prob-key", default="prob_cal_ch2", help="JSON key for Channel 2 probability")
    p.add_argument("--ch2-latency-ms", type=float, default=22.34, help="Measured single-checkpoint Ch2 latency (ms)")
    p.add_argument("--max-budget", type=int, default=8192)
    p.add_argument("--min-thinking-tokens", type=int, default=256)
    p.add_argument("--output-dir", default="results/runs/ch3-m2-exp3")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def fit_positive_platt(logits: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    if len(set(y.tolist())) < 2:
        return 1.0, 0.0
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), y)
    s, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (s, b) if s > 0 else (1.0, 0.0)


def build_y_stable_map(rollout_dir: Path) -> dict[tuple[str, int, int], int]:
    """Build clean suffix answer-stability label across ALL traces (closed & unclosed).

    For closed traces, anchor = final_answer; for unclosed traces, anchor = last checkpoint's
    real forced-close probe_answer. Avoids corrupting unclosed traces with artificial `y_red_self=0`.
    """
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


def fit_calibrated_logistic(
    tr_rows: list[dict],
    cal_rows: list[dict],
    cols: list[str],
    target_key: str,
    tr_label_override: dict[tuple[str, int, int], int] | None = None,
    cal_label_override: dict[tuple[str, int, int], int] | None = None,
) -> tuple[StandardScaler, LogisticRegression, float, float]:
    def _xy(rows: list[dict], override: dict[tuple[str, int, int], int] | None) -> tuple[np.ndarray, np.ndarray]:
        x = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64))
        if override is not None:
            y = np.array(
                [int(override.get((r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])), r[target_key])) for r in rows],
                dtype=np.int64,
            )
        else:
            y = np.array([int(r[target_key]) for r in rows], dtype=np.int64)
        return x, y

    x_tr, y_tr = _xy(tr_rows, tr_label_override)
    x_cal, y_cal = _xy(cal_rows, cal_label_override)
    sc = StandardScaler()
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(sc.fit_transform(x_tr), y_tr)

    eps = 1e-6
    p_cal_raw = np.clip(clf.predict_proba(sc.transform(x_cal))[:, 1], eps, 1 - eps)
    cal_logits = np.log(p_cal_raw / (1.0 - p_cal_raw))
    s, b = fit_positive_platt(cal_logits, y_cal)
    return sc, clf, s, b


def predict_calibrated_map(
    rows: list[dict],
    cols: list[str],
    sc: StandardScaler,
    clf: LogisticRegression,
    s: float,
    b: float,
) -> dict[tuple[str, int, int], float]:
    x = np.nan_to_num(np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64))
    eps = 1e-6
    p_raw = np.clip(clf.predict_proba(sc.transform(x))[:, 1], eps, 1 - eps)
    logits = np.log(p_raw / (1.0 - p_raw))
    probs = sigmoid(s * logits + b)
    return {
        (r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"])): float(p)
        for r, p in zip(rows, probs)
    }


def load_ch2_map(path: Path | None, prob_key: str) -> dict[tuple[str, int, int], float]:
    if path is None or not path.exists():
        return {}
    rows = load_jsonl(path)
    out = {}
    for r in rows:
        pos = int(r["thinking_token_pos"])
        val = r.get(prob_key)
        if val is None:
            # Fallback for eval_ch3_hidden_probe.py output schema
            val = r.get("prob_cal_mean", r.get("prob_cal"))
        if val is not None:
            out[(r["sample_id"], int(r["trace_idx"]), pos)] = float(val)
    return out


def compute_trigger_eligible_mask(thinking_text: str, total_tokens: int, ckpt_positions: list[int], trigger_kind: str) -> list[bool]:
    """Map real text boundaries (`paragraph_boundary` / `reflection_anchor`) onto verified checkpoints."""
    if trigger_kind == "fixed_stride_128":
        return [True] * len(ckpt_positions)
    if trigger_kind == "fixed_stride_256":
        return [(pos % 256 == 0) or (i == len(ckpt_positions) - 1) for i, pos in enumerate(ckpt_positions)]

    if not thinking_text or total_tokens <= 0:
        return [True] * len(ckpt_positions)

    trig = build_checkpoint_trigger(
        "paragraph_boundary" if trigger_kind == "paragraph_boundary" else "reflection_anchor",
        min_tokens=24,
    )
    n_chars = len(thinking_text)
    eligible = []
    prev_char = 0
    for pos in ckpt_positions:
        frac = min(1.0, max(0.0, pos / float(max(total_tokens, 1))))
        cur_char = int(round(frac * n_chars))
        seg = thinking_text[prev_char:cur_char]
        fired = trig.should_trigger(pos, seg)
        eligible.append(fired)
        prev_char = cur_char
    return eligible


def build_trace_records(
    rollout_dir: Path,
    ch1_map: dict[tuple[str, int, int], float],
    ch1_nolen_map: dict[tuple[str, int, int], float],
    outent_map: dict[tuple[str, int, int], float],
    ch2_map: dict[tuple[str, int, int], float],
) -> list[dict]:
    labels = load_jsonl(rollout_dir / "checkpoint_labels.jsonl")
    traces = load_jsonl(rollout_dir / "traces.jsonl")
    tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}

    records = []
    for lb in labels:
        sid = lb["sample_id"]
        tidx = int(lb["trace_idx"])
        tr = tmap[(sid, tidx)]
        ref = lb.get("reference_answer")
        ckpts_enriched = []
        for c in lb.get("checkpoints") or []:
            pos = int(c["thinking_token_pos"])
            key = (sid, tidx, pos)
            ckpts_enriched.append(
                {
                    "ckpt_idx": int(c["ckpt_idx"]),
                    "thinking_token_pos": pos,
                    "ckpt_correct": int(answers_equivalent(c.get("probe_answer"), ref)),
                    "y_red_self": int(c.get("y_red_self", 0)),
                    "y_red_safe": int(c.get("y_red_safe", 0)),
                    "p_ch1": ch1_map.get(key),
                    "p_ch1_nolen": ch1_nolen_map.get(key),
                    "p_outent": outent_map.get(key),
                    "p_ch2": ch2_map.get(key),
                }
            )
        # End-of-budget forced answer for fair s1@8192 ceiling
        if lb.get("has_end_tag"):
            end_forced_corr = int(bool(lb.get("final_answer_correct")))
            end_forced_toks = int(lb["thinking_tokens"])
        elif ckpts_enriched:
            end_forced_corr = int(ckpts_enriched[-1]["ckpt_correct"])
            end_forced_toks = int(ckpts_enriched[-1]["thinking_token_pos"])
        else:
            end_forced_corr = int(bool(lb.get("final_answer_correct")))
            end_forced_toks = int(lb["thinking_tokens"])

        records.append(
            {
                "sample_id": sid,
                "root_id": lb["root_id"],
                "dataset": lb["dataset"],
                "level": lb.get("level"),
                "trace_idx": tidx,
                "has_end_tag": bool(lb.get("has_end_tag")),
                "thinking_tokens": int(lb["thinking_tokens"]),
                "thinking_text": tr.get("thinking_text", ""),
                "final_answer_correct": int(bool(lb.get("final_answer_correct"))),
                "end_forced_correct": end_forced_corr,
                "end_forced_tokens": end_forced_toks,
                "checkpoints": ckpts_enriched,
            }
        )
    return records


def simulate_policy(
    records: list[dict],
    *,
    mode: str,
    model_family: str,
    max_budget: int = 8192,
    min_thinking_tokens: int = 256,
    confirm_window: int = 1,
    tau1: float = 0.70,
    tau2: float = 0.65,
    trigger_kind: str = "fixed_stride_128",
    ch1_score_field: str = "p_ch1",
    ch2_latency_ms: float = 22.34,
) -> dict[str, Any]:
    """Simulate Algorithm 2 exact early stopping over verified trace checkpoints."""
    _, end_tag = default_thinking_tags(model_family)
    n = len(records)
    if n == 0:
        return {}

    raw_corrs = []
    forced_corrs = []
    toks_list = []
    ch2_calls_list = []
    stopped_early_cnt = 0
    interceptions_total = 0
    interceptions_wrong_ckpt = 0
    intercepted_traces_wrong = 0
    intercepted_traces_recovered = 0
    by_level: dict[str, list[tuple[int, int]]] = defaultdict(list)

    for rec in records:
        ckpts = rec["checkpoints"]
        if mode == "full_cot_raw":
            raw_corrs.append(rec["final_answer_correct"])
            forced_corrs.append(rec["final_answer_correct"])
            toks_list.append(rec["thinking_tokens"])
            ch2_calls_list.append(0)
            by_level[str(rec["level"])].append((rec["final_answer_correct"], rec["thinking_tokens"]))
            continue

        if mode == "full_cot_forced":
            raw_corrs.append(rec["final_answer_correct"])
            forced_corrs.append(rec["end_forced_correct"])
            toks_list.append(rec["end_forced_tokens"])
            ch2_calls_list.append(0)
            by_level[str(rec["level"])].append((rec["end_forced_correct"], rec["end_forced_tokens"]))
            continue

        if mode == "static_budget":
            if rec["has_end_tag"] and rec["thinking_tokens"] <= max_budget:
                c_val = rec["final_answer_correct"]
                t_val = rec["thinking_tokens"]
            else:
                elig = [c for c in ckpts if c["thinking_token_pos"] <= max_budget]
                if elig:
                    c_val = elig[-1]["ckpt_correct"]
                    t_val = elig[-1]["thinking_token_pos"]
                    stopped_early_cnt += 1
                else:
                    c_val = rec["end_forced_correct"]
                    t_val = rec["end_forced_tokens"]
            raw_corrs.append(c_val)
            forced_corrs.append(c_val)
            toks_list.append(t_val)
            ch2_calls_list.append(0)
            by_level[str(rec["level"])].append((c_val, t_val))
            continue

        ctrl_mode = {
            "output_entropy": "channel1_only",
            "deer_reflection": "channel1_only",
            "channel1_only": "channel1_only",
            "channel2_only": "channel2_only",
            "dual_gate": "dual_gate",
        }[mode]
        eff_trigger = "reflection_anchor" if mode == "deer_reflection" else trigger_kind
        eligible_mask = compute_trigger_eligible_mask(
            rec["thinking_text"],
            rec["thinking_tokens"],
            [c["thinking_token_pos"] for c in ckpts],
            eff_trigger,
        )

        cfg = DualGateConfig(
            min_thinking_tokens=min_thinking_tokens,
            max_thinking_tokens=max_budget,
            confirm_window=confirm_window,
            redundancy_threshold=tau1,
            confidence_threshold=tau2,
            mode=ctrl_mode,
            end_think_token=end_tag,
        )
        ctrl = DualGateThinkingController(cfg)

        stopped_ckpt = None
        trace_had_wrong_interception = False
        for c, is_elig in zip(ckpts, eligible_mask):
            ctrl.thinking_tokens = c["thinking_token_pos"]
            if not is_elig:
                continue

            if mode in ("output_entropy", "deer_reflection"):
                score1 = c["p_outent"]
                if score1 is None:
                    continue
                dec = ctrl.evaluate_step(True, redundancy_fn=lambda s=score1: s)
            elif mode == "channel1_only":
                score1 = c[ch1_score_field]
                if score1 is None:
                    continue
                dec = ctrl.evaluate_step(True, redundancy_fn=lambda s=score1: s)
            elif mode == "channel2_only":
                score2 = c["p_ch2"]
                if score2 is None:
                    continue
                dec = ctrl.evaluate_step(True, probe_confidence_fn=lambda s=score2: s)
            else:  # dual_gate
                score1 = c[ch1_score_field]
                score2 = c["p_ch2"]
                if score1 is None:
                    continue
                if score2 is None:
                    score2 = 1.0  # fail-safe if missing
                dec = ctrl.evaluate_step(
                    True,
                    redundancy_fn=lambda s=score1: s,
                    probe_confidence_fn=lambda s=score2: s,
                )

            if dec.action == "intercept_risk":
                interceptions_total += 1
                if c["ckpt_correct"] == 0:
                    interceptions_wrong_ckpt += 1
                    trace_had_wrong_interception = True
            elif dec.action in ("early_stop", "budget_stop"):
                stopped_ckpt = c
                stopped_early_cnt += 1
                break

        if stopped_ckpt is not None:
            c_raw = stopped_ckpt["ckpt_correct"]
            c_forced = stopped_ckpt["ckpt_correct"]
            t_used = stopped_ckpt["thinking_token_pos"]
        else:
            c_raw = rec["final_answer_correct"]
            c_forced = rec["end_forced_correct"]
            t_used = rec["end_forced_tokens"]

        if trace_had_wrong_interception:
            intercepted_traces_wrong += 1
            if c_forced == 1:
                intercepted_traces_recovered += 1

        raw_corrs.append(c_raw)
        forced_corrs.append(c_forced)
        toks_list.append(t_used)
        ch2_calls_list.append(ctrl.stats.gate2_calls)
        by_level[str(rec["level"])].append((c_forced, t_used))

    full_mean_tok = float(np.mean([r["end_forced_tokens"] for r in records]))
    mean_tok = float(np.mean(toks_list))
    mean_ch2_calls = float(np.mean(ch2_calls_list))

    level_summary = {}
    for lv in sorted(by_level.keys()):
        pairs = by_level[lv]
        level_summary[lv] = {
            "n": len(pairs),
            "acc_forced": round(float(np.mean([p[0] for p in pairs])), 4),
            "mean_thinking_tokens": round(float(np.mean([p[1] for p in pairs])), 1),
        }

    return {
        "n_traces": n,
        "acc_raw": round(float(np.mean(raw_corrs)), 4),
        "acc_forced": round(float(np.mean(forced_corrs)), 4),
        "mean_thinking_tokens": round(mean_tok, 1),
        "token_saving_pct": round((1.0 - mean_tok / max(full_mean_tok, 1.0)) * 100.0, 2),
        "early_stop_rate_pct": round(stopped_early_cnt / n * 100.0, 2),
        "mean_ch2_calls_per_trace": round(mean_ch2_calls, 3),
        "mean_ch2_overhead_ms": round(mean_ch2_calls * ch2_latency_ms, 2),
        "interception_audit": {
            "total_interceptions": interceptions_total,
            "intercepted_wrong_ckpts": interceptions_wrong_ckpt,
            "wrong_interception_precision": round(interceptions_wrong_ckpt / max(interceptions_total, 1), 4),
            "intercepted_wrong_traces": intercepted_traces_wrong,
            "recovered_correct_traces": intercepted_traces_recovered,
            "recovery_rate": round(intercepted_traces_recovered / max(intercepted_traces_wrong, 1), 4),
        },
        "by_level": level_summary,
    }


def select_global_operating_point_on_cal(
    cal_records: list[dict],
    model_family: str,
    has_ch2: bool,
    min_thinking_tokens: int,
    max_budget: int,
    ch2_latency_ms: float,
) -> dict[str, Any]:
    """Strictly select SINGLE global operating thresholds on `calibration` (zero test leakage).

    Objective: maximize token savings subject to `acc_forced >= cal_full_forced_acc - 0.015`
    (<= 1.5 pp accuracy drop tolerance on calibration set).
    """
    base = simulate_policy(cal_records, mode="full_cot_forced", model_family=model_family)
    acc_floor = base["acc_forced"] - 0.015

    # Channel 1 operating point
    best_ch1 = None
    for w in (1, 2):
        for tau1 in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95]:
            res = simulate_policy(
                cal_records,
                mode="channel1_only",
                model_family=model_family,
                max_budget=max_budget,
                min_thinking_tokens=min_thinking_tokens,
                confirm_window=w,
                tau1=tau1,
            )
            cand = {"confirm_window": w, "tau1": tau1, "cal_metrics": res}
            if res["acc_forced"] >= acc_floor:
                if best_ch1 is None or res["token_saving_pct"] > best_ch1["cal_metrics"]["token_saving_pct"]:
                    best_ch1 = cand
    if best_ch1 is None:
        # Fallback: highest accuracy then highest saving
        best_ch1 = {"confirm_window": 2, "tau1": 0.90, "cal_metrics": base}

    # Dual-gate operating point
    best_dg = None
    best_dg_conservative = None
    if has_ch2:
        for w in (1, 2):
            for tau1 in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
                for tau2 in [0.55, 0.65, 0.70, 0.75, 0.80, 0.85]:
                    res = simulate_policy(
                        cal_records,
                        mode="dual_gate",
                        model_family=model_family,
                        max_budget=max_budget,
                        min_thinking_tokens=min_thinking_tokens,
                        confirm_window=w,
                        tau1=tau1,
                        tau2=tau2,
                        ch2_latency_ms=ch2_latency_ms,
                    )
                    cand = {"confirm_window": w, "tau1": tau1, "tau2": tau2, "cal_metrics": res}
                    if res["acc_forced"] >= acc_floor:
                        if best_dg is None or res["token_saving_pct"] > best_dg["cal_metrics"]["token_saving_pct"]:
                            best_dg = cand
                    if res["acc_forced"] >= base["acc_forced"] - 0.005:
                        if best_dg_conservative is None or res["token_saving_pct"] > best_dg_conservative["cal_metrics"]["token_saving_pct"]:
                            best_dg_conservative = cand

    return {
        "cal_full_forced_acc": base["acc_forced"],
        "cal_full_mean_tokens": base["mean_thinking_tokens"],
        "selected_channel1": best_ch1,
        "selected_dual_gate_balanced": best_dg,
        "selected_dual_gate_conservative": best_dg_conservative,
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    rollout_base = Path(args.rollout_base)
    tr_feats = load_jsonl(Path(args.sig_train_dir) / "checkpoint_features.jsonl")
    cal_feats = load_jsonl(Path(args.sig_cal_dir) / "checkpoint_features.jsonl")

    # Plan C Online Gate 1: 3 zero-kernel pure internal signals (Drift + KV Norm + Cache Sim, NO position shortcut!)
    # We also fit the `+position` variant (`ch1_plus_len`) as an explicit ablation proving position-free superiority online.
    layers = sorted({int(k.split("_", 1)[0][1:]) for k in tr_feats[0] if k.startswith("L") and "_depth_drift" in k})
    ch1_pure_cols = [
        f"L{l}_{m}"
        for l in layers
        for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean", "depth_drift", "step_drift", "cache_sim_max")
    ]
    ch1_pluslen_cols = ch1_pure_cols + ["thinking_token_pos", "ckpt_idx"]
    outent_cols = ["output_entropy"]

    tr_stab = build_y_stable_map(rollout_base / "train")
    cal_stab = build_y_stable_map(rollout_base / "calibration")

    # Fit strictly on ALL train checkpoints using clean suffix-stability `y_stable`
    sc_c1, clf_c1, s_c1, b_c1 = fit_calibrated_logistic(tr_feats, cal_feats, ch1_pure_cols, "y_red_self", tr_stab, cal_stab)
    sc_c1l, clf_c1l, s_c1l, b_c1l = fit_calibrated_logistic(tr_feats, cal_feats, ch1_pluslen_cols, "y_red_self", tr_stab, cal_stab)
    sc_oe, clf_oe, s_oe, b_oe = fit_calibrated_logistic(tr_feats, cal_feats, outent_cols, "y_red_self", tr_stab, cal_stab)

    cal_ch1 = predict_calibrated_map(cal_feats, ch1_pure_cols, sc_c1, clf_c1, s_c1, b_c1)
    cal_ch1l = predict_calibrated_map(cal_feats, ch1_pluslen_cols, sc_c1l, clf_c1l, s_c1l, b_c1l)
    cal_oe = predict_calibrated_map(cal_feats, outent_cols, sc_oe, clf_oe, s_oe, b_oe)
    cal_ch2 = load_ch2_map(Path(args.cal_ch2_preds) if args.cal_ch2_preds else None, args.ch2_prob_key)

    cal_records = build_trace_records(rollout_base / "calibration", cal_ch1, cal_ch1l, cal_oe, cal_ch2)
    cal_selection = select_global_operating_point_on_cal(
        cal_records,
        model_family=args.model_family,
        has_ch2=bool(cal_ch2),
        min_thinking_tokens=args.min_thinking_tokens,
        max_budget=args.max_budget,
        ch2_latency_ms=args.ch2_latency_ms,
    )

    # Evaluate every test suite
    all_test_results: dict[str, Any] = {}
    for raw in args.test_specs:
        parts = raw.split(":")
        split_name = parts[0]
        sig_dir = Path(parts[1])
        ch2_path = Path(parts[2]) if len(parts) >= 3 and parts[2] else None

        te_feats = load_jsonl(sig_dir / "checkpoint_features.jsonl")
        te_ch1 = predict_calibrated_map(te_feats, ch1_pure_cols, sc_c1, clf_c1, s_c1, b_c1)
        te_ch1l = predict_calibrated_map(te_feats, ch1_pluslen_cols, sc_c1l, clf_c1l, s_c1l, b_c1l)
        te_oe = predict_calibrated_map(te_feats, outent_cols, sc_oe, clf_oe, s_oe, b_oe)
        te_ch2 = load_ch2_map(ch2_path, args.ch2_prob_key)

        te_records = build_trace_records(rollout_base / split_name, te_ch1, te_ch1l, te_oe, te_ch2)

        # Strict root_id leakage guard
        r_tr = {r["root_id"] for r in tr_feats}
        r_cal = {r["root_id"] for r in cal_records}
        r_te = {r["root_id"] for r in te_records}
        if (r_tr | r_cal) & r_te:
            raise RuntimeError(f"Cross-split root_id leakage detected on {split_name}!")

        suite: dict[str, Any] = {
            "full_cot_raw": simulate_policy(te_records, mode="full_cot_raw", model_family=args.model_family),
            "full_cot_forced_8192": simulate_policy(te_records, mode="full_cot_forced", model_family=args.model_family),
            "s1_static_budgets": {},
            "output_entropy_sweep": {},
            "deer_reflection_sweep": {},
            "channel1_plan_c_sweep": {},
            "channel1_nolen_sweep": {},
            "channel2_only_sweep": {},
            "dual_gate_sweep": {},
            "global_calibrated_operating_points": {},
            "checkpoint_granularity_ablation": {},
        }

        for b_val in [256, 512, 1024, 2048, 4096]:
            suite["s1_static_budgets"][f"B={b_val}"] = simulate_policy(
                te_records, mode="static_budget", model_family=args.model_family, max_budget=b_val
            )

        for t_oe in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
            suite["output_entropy_sweep"][f"tau={t_oe}"] = simulate_policy(
                te_records,
                mode="output_entropy",
                model_family=args.model_family,
                max_budget=args.max_budget,
                min_thinking_tokens=args.min_thinking_tokens,
                confirm_window=2,
                tau1=t_oe,
            )
            suite["deer_reflection_sweep"][f"tau={t_oe}"] = simulate_policy(
                te_records,
                mode="deer_reflection",
                model_family=args.model_family,
                max_budget=args.max_budget,
                min_thinking_tokens=args.min_thinking_tokens,
                confirm_window=1,
                tau1=t_oe,
            )

        for w in (1, 2):
            for t1 in [0.50, 0.65, 0.75, 0.80, 0.85, 0.90, 0.95]:
                suite["channel1_plan_c_sweep"][f"W={w},tau1={t1}"] = simulate_policy(
                    te_records,
                    mode="channel1_only",
                    model_family=args.model_family,
                    max_budget=args.max_budget,
                    min_thinking_tokens=args.min_thinking_tokens,
                    confirm_window=w,
                    tau1=t1,
                    ch1_score_field="p_ch1",
                )
        for t1 in [0.50, 0.65, 0.75, 0.85, 0.90]:
            suite["channel1_nolen_sweep"][f"pluslen_W=2,tau1={t1}"] = simulate_policy(
                te_records,
                mode="channel1_only",
                model_family=args.model_family,
                max_budget=args.max_budget,
                min_thinking_tokens=args.min_thinking_tokens,
                confirm_window=2,
                tau1=t1,
                ch1_score_field="p_ch1_nolen",
            )

        if te_ch2:
            for t2 in [0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
                suite["channel2_only_sweep"][f"tau2={t2}"] = simulate_policy(
                    te_records,
                    mode="channel2_only",
                    model_family=args.model_family,
                    max_budget=args.max_budget,
                    min_thinking_tokens=args.min_thinking_tokens,
                    tau2=t2,
                    ch2_latency_ms=args.ch2_latency_ms,
                )
            for w in (1, 2):
                for t1 in [0.60, 0.70, 0.80, 0.90]:
                    for t2 in [0.65, 0.75, 0.80, 0.85]:
                        suite["dual_gate_sweep"][f"W={w},tau1={t1},tau2={t2}"] = simulate_policy(
                            te_records,
                            mode="dual_gate",
                            model_family=args.model_family,
                            max_budget=args.max_budget,
                            min_thinking_tokens=args.min_thinking_tokens,
                            confirm_window=w,
                            tau1=t1,
                            tau2=t2,
                            ch2_latency_ms=args.ch2_latency_ms,
                        )

        # Evaluate SINGLE globally calibrated operating points (fixed on calibration, untouched test)
        c1_op = cal_selection["selected_channel1"]
        suite["global_calibrated_operating_points"]["channel1_plan_c"] = {
            "config": {"confirm_window": c1_op["confirm_window"], "tau1": c1_op["tau1"]},
            "metrics": simulate_policy(
                te_records,
                mode="channel1_only",
                model_family=args.model_family,
                max_budget=args.max_budget,
                min_thinking_tokens=args.min_thinking_tokens,
                confirm_window=c1_op["confirm_window"],
                tau1=c1_op["tau1"],
            ),
        }

        for tag in ("selected_dual_gate_balanced", "selected_dual_gate_conservative"):
            dg_op = cal_selection.get(tag)
            if dg_op and te_ch2:
                suite["global_calibrated_operating_points"][tag.replace("selected_", "")] = {
                    "config": {
                        "confirm_window": dg_op["confirm_window"],
                        "tau1": dg_op["tau1"],
                        "tau2": dg_op["tau2"],
                    },
                    "metrics": simulate_policy(
                        te_records,
                        mode="dual_gate",
                        model_family=args.model_family,
                        max_budget=args.max_budget,
                        min_thinking_tokens=args.min_thinking_tokens,
                        confirm_window=dg_op["confirm_window"],
                        tau1=dg_op["tau1"],
                        tau2=dg_op["tau2"],
                        ch2_latency_ms=args.ch2_latency_ms,
                    ),
                }

        # Checkpoint granularity ablation at the calibrated operating point
        op_mode = "dual_gate" if (cal_selection.get("selected_dual_gate_balanced") and te_ch2) else "channel1_only"
        op_cfg = (
            cal_selection["selected_dual_gate_balanced"]
            if op_mode == "dual_gate"
            else cal_selection["selected_channel1"]
        )
        for trig_kind in ("fixed_stride_128", "fixed_stride_256", "paragraph_boundary", "reflection_anchor"):
            suite["checkpoint_granularity_ablation"][trig_kind] = simulate_policy(
                te_records,
                mode=op_mode,
                model_family=args.model_family,
                max_budget=args.max_budget,
                min_thinking_tokens=args.min_thinking_tokens,
                confirm_window=op_cfg["confirm_window"],
                tau1=op_cfg["tau1"],
                tau2=op_cfg.get("tau2", 0.75),
                trigger_kind=trig_kind,
                ch2_latency_ms=args.ch2_latency_ms,
            )

        all_test_results[split_name] = suite

    out = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "model_family": args.model_family,
        "full_attn_layers": layers,
        "plan_c_pure_internal_features": ch1_pure_cols,
        "calibration_selection": cal_selection,
        "test_results": all_test_results,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Compact console summary
    print(f"=== {args.experiment_id} SUMMARY ===")
    for split_name, suite in all_test_results.items():
        print(f"\n[{split_name}]")
        for label, m in [
            ("Full CoT (Raw)", suite["full_cot_raw"]),
            ("Full CoT + EndClose (8192)", suite["full_cot_forced_8192"]),
            ("s1 B=1024", suite["s1_static_budgets"]["B=1024"]),
            ("s1 B=2048", suite["s1_static_budgets"]["B=2048"]),
            ("s1 B=4096", suite["s1_static_budgets"]["B=4096"]),
        ]:
            print(f"  {label:30s} acc={m['acc_forced']*100:5.1f}%  tok={m['mean_thinking_tokens']:6.1f}  save={m['token_saving_pct']:5.1f}%")
        for k, entry in suite["global_calibrated_operating_points"].items():
            m = entry["metrics"]
            ia = m["interception_audit"]
            print(
                f"  GLOBAL {k:23s} acc={m['acc_forced']*100:5.1f}%  tok={m['mean_thinking_tokens']:6.1f}  "
                f"save={m['token_saving_pct']:5.1f}%  ch2_calls={m['mean_ch2_calls_per_trace']:.2f} "
                f"({m['mean_ch2_overhead_ms']:.1f}ms)  intercept={ia['intercepted_wrong_ckpts']}/{ia['total_interceptions']} "
                f"recov={ia['recovered_correct_traces']}/{ia['intercepted_wrong_traces']}"
            )


if __name__ == "__main__":
    main()
