#!/usr/bin/env python3
"""M2.5 Batch 3A (CH3-P0-05): True Online Closed-Loop Early Stopping & Replay-Online Equivalence Audit.

Two-part live verification on GPU using Qwen3.5-9B + frozen single-model `seed_42` Channel 2
Active KV Probe + frozen Plan C Channel 1 discriminator + hardened fail-closed DualGateThinkingController:

Part 1 — Fixed-Prefix Replay–Online Equivalence & Future-Invariance Audit:
  On 12 diverse test traces (4 GSM8K + 4 MATH-500 + 4 AIME), verifies:
    (a) Strict future invariance: replacing all tokens after prefix `p_len` with arbitrary random tokens
        changes live Channel 2 logit by ~0 (bit-exact or bf16 rounding).
    (b) Incremental KV-cache vs offline `capture_full_attn_kv` vs saved M2 `raw_test_*.jsonl` equivalence
        (max_abs_diff, mean_abs_diff, and 100% Gate-2 decision agreement).

Part 2 — True Online Closed-Loop Live Generation (ZERO precomputed budgets, ZERO replay):
  Runs true incremental KV-cache decoding (`do_sample=False`, identical token trajectory prior to stop)
  on 24 stratified untouched test problems (12 GSM8K + 12 MATH-500 across L1-L5), comparing:
    - Full CoT (live generation up to max_thinking_tokens=4096)
    - True Online Single-Model Dual-Gate (`W=2, tau1=0.70, tau2=0.85`, fail-closed, live KV reuse)
  Reports real live accuracy, real live thinking/total tokens, real live wall-clock speedup,
  and real live Ch1/Ch2 ms overhead per problem.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from state_inference.kv_probe.hybrid_active_probe import FrozenFullAttnKV, HybridActiveKVProbe
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.dual_gate import DualGateConfig, DualGateThinkingController
from state_inference.thinking.parsing import (
    answers_equivalent,
    default_thinking_tags,
    extract_math_answer,
    parse_thinking_response,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--model-family", default="qwen3", choices=("qwen3", "gemma4"))
    p.add_argument("--ckpt-dir", default="results/runs/ch3-m2-exp3/m2-ch2-ckptcorr-qwen35-001")
    p.add_argument("--train-sig-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-train-001")
    p.add_argument("--cal-sig-dir", default="results/runs/ch3-m1-signals/m1-sig-qwen35-9b-calibration-001")
    p.add_argument("--rollout-base", default="results/runs/ch3-m1-rollouts/m1-full-qwen35-9b-001")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--n-gsm8k", type=int, default=12)
    p.add_argument("--n-math500", type=int, default=12)
    p.add_argument("--ckpt-stride", type=int, default=128)
    p.add_argument("--max-thinking-tokens", type=int, default=4096)
    p.add_argument("--max-answer-tokens", type=int, default=256)
    p.add_argument("--confirm-window", type=int, default=2)
    p.add_argument("--tau1", type=float, default=0.70)
    p.add_argument("--tau2", type=float, default=0.85)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def sigmoid_scalar(x: float) -> float:
    return float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x)))))


def fit_positive_platt(logits_cal: np.ndarray, y_cal: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=10.0, solver="lbfgs")
    lr.fit(logits_cal.reshape(-1, 1), y_cal)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    if slope <= 0.0:
        return 1.0, 0.0
    return slope, intercept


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


def fit_ch1_plan_c(
    train_sig_dir: Path, cal_sig_dir: Path, rollout_base: Path, full_attn_layers: list[int]
) -> dict[str, Any]:
    """Fit exact frozen Plan C pure-internal Channel 1 (`y_stable`, NO position) + Platt scaling."""
    tr_rows = load_jsonl(train_sig_dir / "checkpoint_features.jsonl")
    cal_rows = load_jsonl(cal_sig_dir / "checkpoint_features.jsonl")
    tr_stab = build_y_stable_map(rollout_base / "train")
    cal_stab = build_y_stable_map(rollout_base / "calibration")

    kv_cols = [f"L{l}_{m}" for l in full_attn_layers for m in ("k_norm_rel", "v_norm_rel", "k_norm_mean", "v_norm_mean")]
    drift_cols = [f"L{l}_{m}" for l in full_attn_layers for m in ("depth_drift", "step_drift")]
    sim_cols = [f"L{l}_cache_sim_max" for l in full_attn_layers]
    cols = kv_cols + drift_cols + sim_cols

    def make_xy(rows: list[dict], smap: dict) -> tuple[np.ndarray, np.ndarray]:
        x = np.array([[float(r.get(c, 0.0)) for c in cols] for r in rows], dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        y = np.array([smap[(r["sample_id"], int(r["trace_idx"]), int(r["thinking_token_pos"]))] for r in rows], dtype=np.int64)
        return x, y

    x_tr, y_tr = make_xy(tr_rows, tr_stab)
    x_cal, y_cal = make_xy(cal_rows, cal_stab)
    scaler = StandardScaler()
    x_tr_s = scaler.fit_transform(x_tr)
    x_cal_s = scaler.transform(x_cal)
    clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(x_tr_s, y_tr)
    eps = 1e-6
    p_cal_r = np.clip(clf.predict_proba(x_cal_s)[:, 1], eps, 1.0 - eps)
    slope, intercept = fit_positive_platt(np.log(p_cal_r / (1.0 - p_cal_r)), y_cal)
    return {
        "cols": cols,
        "scaler": scaler,
        "clf": clf,
        "platt_slope": slope,
        "platt_intercept": intercept,
    }


def sample_next_token(logits_1d: torch.Tensor, generator: torch.Generator, temperature: float = 0.6, top_p: float = 0.95, top_k: int = 20) -> int:
    """Deterministic paired on-policy sampling (T=0.6, top_p=0.95, top_k=20) matching Qwen3.5 official decode."""
    if temperature <= 0.0:
        return int(logits_1d.argmax(dim=-1).item())
    scaled = logits_1d.float() / float(temperature)
    if top_k > 0 and top_k < scaled.shape[-1]:
        vals, idxs = torch.topk(scaled, top_k)
        probs = torch.softmax(vals, dim=-1)
        if top_p < 1.0:
            cum = torch.cumsum(probs, dim=-1)
            mask = cum - probs > top_p
            probs = probs.masked_fill(mask, 0.0)
            probs = probs / probs.sum().clamp_min(1e-12)
        pick = int(torch.multinomial(probs, num_samples=1, generator=generator).item())
        return int(idxs[pick].item())
    probs = torch.softmax(scaled, dim=-1)
    return int(torch.multinomial(probs, num_samples=1, generator=generator).item())


def fit_ch2_platt(ckpt_dir: Path, seed: int) -> tuple[float, float]:
    """Fit exact Platt scaling for single-model `seed` on calibration split."""
    cal_rows = load_jsonl(ckpt_dir / "eval_splits" / "raw_calibration.jsonl")
    logits = np.array([float(r[f"logit_s{seed}"]) for r in cal_rows], dtype=np.float64)
    y = np.array([int(r["y_ckpt_corr"]) for r in cal_rows], dtype=np.int64)
    return fit_positive_platt(logits, y)


def extract_kv_from_cache(past_kv: Any, full_attn_layers: list[int]) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
    """Read-only extraction of full-attention (K, V) from HuggingFace DynamicCache / Qwen3_5DynamicCache."""
    out: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    if hasattr(past_kv, "key_cache") and hasattr(past_kv, "value_cache"):
        for l_idx in full_attn_layers:
            k = past_kv.key_cache[l_idx]
            v = past_kv.value_cache[l_idx]
            if k is None or v is None:
                raise RuntimeError(f"Missing KV tensor in past_key_values at layer {l_idx}")
            out[l_idx] = (k.detach(), v.detach())
        return out
    if hasattr(past_kv, "layers"):
        for l_idx in full_attn_layers:
            layer_cache = past_kv.layers[l_idx]
            out[l_idx] = (layer_cache.keys.detach(), layer_cache.values.detach())
        return out
    # Legacy tuple-of-tuples fallback
    for l_idx in full_attn_layers:
        k, v = past_kv[l_idx]
        out[l_idx] = (k.detach(), v.detach())
    return out


def compute_online_ch1_features(
    kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]],
    depth_drift: dict[int, float],
    step_drift: dict[int, float],
    full_attn_layers: list[int],
    thinking_token_pos: int,
    ckpt_idx: int,
    kv_norm_window: int = 32,
    cache_block_size: int = 32,
    exclude_recent_blocks: int = 1,
) -> dict[str, float]:
    """Compute exact Plan C Channel 1 features at the current live token from read-only KV cache."""
    eps = 1e-9
    feats: dict[str, float] = {
        "thinking_token_pos": float(thinking_token_pos),
        "ckpt_idx": float(ckpt_idx),
    }
    for l_idx in full_attn_layers:
        key_states, value_states = kv_by_layer[l_idx]
        seq_len = int(key_states.shape[2])
        pos = seq_len - 1
        w_start = max(0, pos - kv_norm_window)

        k_win = key_states[0, :, w_start : pos + 1, :].float().norm(dim=-1).mean(dim=0)
        v_win = value_states[0, :, w_start : pos + 1, :].float().norm(dim=-1).mean(dim=0)
        k_cur = float(k_win[-1].item())
        v_cur = float(v_win[-1].item())
        if len(k_win) > 1:
            k_ref = float(k_win[:-1].mean().item())
            v_ref = float(v_win[:-1].mean().item())
        else:
            k_ref, v_ref = k_cur, v_cur

        # Block-level key cosine similarity (exact formula from ReadOnlySignalCollector)
        k_flat = key_states[0].float().permute(1, 0, 2).reshape(seq_len, -1)
        cur_start = max(0, pos - cache_block_size + 1)
        cur_vec = k_flat[cur_start : pos + 1].mean(dim=0)
        cur_vec = cur_vec / cur_vec.norm().clamp_min(eps)

        cur_block_idx = pos // cache_block_size
        eligible_end = cur_block_idx - exclude_recent_blocks
        if eligible_end > 0:
            trimmed = k_flat[: eligible_end * cache_block_size].view(eligible_end, cache_block_size, -1)
            b_mean = trimmed.mean(dim=1)
            b_mean = b_mean / b_mean.norm(dim=-1, keepdim=True).clamp_min(eps)
            s_max = float(torch.mv(b_mean, cur_vec).max().clamp(-1.0, 1.0).item())
        else:
            s_max = 0.0

        feats[f"L{l_idx}_k_norm_mean"] = k_cur
        feats[f"L{l_idx}_v_norm_mean"] = v_cur
        feats[f"L{l_idx}_k_norm_rel"] = k_cur / (k_ref + eps)
        feats[f"L{l_idx}_v_norm_rel"] = v_cur / (v_ref + eps)
        feats[f"L{l_idx}_cache_sim_max"] = s_max
        feats[f"L{l_idx}_depth_drift"] = float(depth_drift.get(l_idx, 0.0))
        feats[f"L{l_idx}_step_drift"] = float(step_drift.get(l_idx, 0.0))
    return feats


class LiveLayerDriftTracker:
    """Zero-perturbation hooks tracking depth drift & segment-mean step drift during live decoding."""

    def __init__(self, layers: Any, full_attn_layers: list[int]):
        self.layers = layers
        self.full_attn_layers = list(full_attn_layers)
        self.enabled = False
        self.last_depth_drift: dict[int, float] = {}
        self.seg_sum: dict[int, torch.Tensor | None] = {l: None for l in self.full_attn_layers}
        self.seg_count: dict[int, int] = {l: 0 for l in self.full_attn_layers}
        self.prev_seg_mean: dict[int, torch.Tensor | None] = {l: None for l in self.full_attn_layers}
        self._hooks: list[Any] = []

    def reset(self) -> None:
        self.last_depth_drift = {}
        self.seg_sum = {l: None for l in self.full_attn_layers}
        self.seg_count = {l: 0 for l in self.full_attn_layers}
        self.prev_seg_mean = {l: None for l in self.full_attn_layers}

    def snapshot_and_roll_segment(self) -> tuple[dict[int, float], dict[int, float]]:
        step_drift: dict[int, float] = {}
        for l_idx in self.full_attn_layers:
            cnt = self.seg_count[l_idx]
            ssum = self.seg_sum[l_idx]
            if cnt > 0 and ssum is not None:
                cur_mean = ssum / float(cnt)
                if self.prev_seg_mean[l_idx] is not None:
                    c = F.cosine_similarity(
                        cur_mean.unsqueeze(0), self.prev_seg_mean[l_idx].unsqueeze(0), dim=-1, eps=1e-9
                    )
                    step_drift[l_idx] = float(1.0 - c.clamp(-1.0, 1.0).item())
                else:
                    step_drift[l_idx] = 0.0
                self.prev_seg_mean[l_idx] = cur_mean
                self.seg_sum[l_idx] = None
                self.seg_count[l_idx] = 0
            else:
                step_drift[l_idx] = 0.0
        return dict(self.last_depth_drift), step_drift

    def __enter__(self) -> "LiveLayerDriftTracker":
        def make_hook(l_idx: int):
            def hook(_mod, inputs, output):
                if not self.enabled:
                    return
                with torch.no_grad():
                    h_in = inputs[0] if isinstance(inputs, tuple) else inputs
                    h_out = output[0] if isinstance(output, tuple) else output
                    # h_out: [1, T_step, D]
                    in_last = h_in[0, -1, :].float()
                    out_last = h_out[0, -1, :].float()
                    cos_d = F.cosine_similarity(out_last.unsqueeze(0), in_last.unsqueeze(0), dim=-1, eps=1e-9)
                    self.last_depth_drift[l_idx] = float(1.0 - cos_d.clamp(-1.0, 1.0).item())
                    chunk_sum = h_out[0].float().sum(dim=0)
                    if self.seg_sum[l_idx] is None:
                        self.seg_sum[l_idx] = chunk_sum
                    else:
                        self.seg_sum[l_idx] = self.seg_sum[l_idx] + chunk_sum
                    self.seg_count[l_idx] += int(h_out.shape[1])

            return hook

        for l_idx in self.full_attn_layers:
            self._hooks.append(self.layers[l_idx].register_forward_hook(make_hook(l_idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


@torch.no_grad()
def run_part1_equivalence_audit(
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    ckpt_dir: Path,
    rollout_base: Path,
    seed: int,
    ch2_platt: tuple[float, float],
    tau2: float,
    model_family: str,
) -> dict[str, Any]:
    """Part 1: Fixed-prefix replay-online equivalence & strict future invariance on 12 traces."""
    start_tag, _ = default_thinking_tags(model_family)
    slope, intercept = ch2_platt
    records = []
    rng = np.random.default_rng(12345)

    for split_name in ("test_gsm8k", "test_math500", "test_aime"):
        raw_rows = load_jsonl(ckpt_dir / "eval_splits" / f"raw_{split_name}.jsonl")
        traces = load_jsonl(rollout_base / split_name / "traces.jsonl")
        tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}

        # Pick 4 distinct traces with a mid-trace checkpoint (thinking_token_pos >= 256)
        by_trace: dict[tuple[str, int], list[dict]] = {}
        for r in raw_rows:
            by_trace.setdefault((r["sample_id"], int(r["trace_idx"])), []).append(r)

        picked = 0
        for (sid, tidx), ckpts in by_trace.items():
            mid = [c for c in ckpts if 256 <= int(c["thinking_token_pos"]) <= 1536]
            if not mid:
                continue
            target_c = mid[len(mid) // 2]
            tr = tmap[(sid, tidx)]
            prompt_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
            if not tr["prompt_started_thinking"]:
                prompt_ids = prompt_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
            think_ids = tokenizer.encode(tr["thinking_text"], add_special_tokens=False)
            full_ids = prompt_ids + think_ids
            p_len = len(prompt_ids) + int(target_c["thinking_token_pos"])
            if p_len > len(full_ids) or p_len > 4096:
                continue

            prefix_ids = full_ids[:p_len]
            # (A) Live online prefix-only incremental cache (prefill prefix[:-16], then step last 16 tokens!)
            split_pt = max(1, p_len - 16)
            inp_pre = torch.tensor([prefix_ids[:split_pt]], dtype=torch.long, device="cuda:0")
            out = model(input_ids=inp_pre, use_cache=True)
            past_kv = out.past_key_values
            for tok_id in prefix_ids[split_pt:]:
                out = model(
                    input_ids=torch.tensor([[tok_id]], dtype=torch.long, device="cuda:0"),
                    past_key_values=past_kv,
                    use_cache=True,
                )
                past_kv = out.past_key_values

            live_kv = extract_kv_from_cache(past_kv, probe.full_attn_layers)
            fkv_live = FrozenFullAttnKV(kv_by_layer=live_kv, seq_len=p_len)
            logit_live = float(probe.forward_from_kv(fkv_live, [p_len])[0].item())
            del past_kv, out, fkv_live, live_kv

            # (B) Prefix + completely altered random future suffix (strict causality test)
            rand_suffix = rng.integers(100, 50000, size=128).tolist()
            inp_alt = torch.tensor([prefix_ids + rand_suffix], dtype=torch.long, device="cuda:0")
            fkv_alt = probe.capture_full_attn_kv(inp_alt)
            logit_alt_future = float(probe.forward_from_kv(fkv_alt, [p_len])[0].item())
            del fkv_alt, inp_alt

            # (C) Offline saved M2 raw logit
            logit_offline = float(target_c[f"logit_s{seed}"])
            prob_live = sigmoid_scalar(slope * logit_live + intercept)
            prob_offline = sigmoid_scalar(slope * logit_offline + intercept)

            records.append(
                {
                    "split": split_name,
                    "sample_id": sid,
                    "thinking_token_pos": int(target_c["thinking_token_pos"]),
                    "p_len": p_len,
                    "logit_live_incremental": round(logit_live, 6),
                    "logit_altered_future": round(logit_alt_future, 6),
                    "logit_offline_saved": round(logit_offline, 6),
                    "abs_diff_future_invariance": round(abs(logit_live - logit_alt_future), 6),
                    "abs_diff_live_vs_offline": round(abs(logit_live - logit_offline), 6),
                    "prob_live": round(prob_live, 6),
                    "prob_offline": round(prob_offline, 6),
                    "gate2_decision_agree": bool((prob_live >= tau2) == (prob_offline >= tau2)),
                }
            )
            picked += 1
            if picked >= 4:
                break
        torch.cuda.empty_cache()

    fut_diffs = [r["abs_diff_future_invariance"] for r in records]
    off_diffs = [r["abs_diff_live_vs_offline"] for r in records]
    agrees = [r["gate2_decision_agree"] for r in records]
    return {
        "n_traces_audited": len(records),
        "future_invariance_max_abs_logit_diff": round(max(fut_diffs), 6) if fut_diffs else None,
        "future_invariance_mean_abs_logit_diff": round(float(np.mean(fut_diffs)), 6) if fut_diffs else None,
        "live_vs_offline_max_abs_logit_diff": round(max(off_diffs), 6) if off_diffs else None,
        "live_vs_offline_mean_abs_logit_diff": round(float(np.mean(off_diffs)), 6) if off_diffs else None,
        "gate2_decision_agreement_rate": round(float(np.mean(agrees)), 4) if agrees else None,
        "per_trace": records,
    }


@torch.no_grad()
def run_live_generation_one(
    *,
    model: Any,
    tokenizer: Any,
    probe: HybridActiveKVProbe,
    drift_tracker: LiveLayerDriftTracker,
    ch1_bundle: dict[str, Any],
    ch2_platt: tuple[float, float],
    prompt_text: str,
    prompt_started_thinking: bool,
    mode: str,
    model_family: str,
    ckpt_stride: int,
    max_thinking_tokens: int,
    max_answer_tokens: int,
    confirm_window: int,
    tau1: float,
    tau2: float,
    rng_seed: int = 42,
) -> dict[str, Any]:
    """True online incremental KV-cache decoding for ONE problem (Full CoT or Online Dual-Gate)."""
    gen = torch.Generator(device="cuda:0")
    gen.manual_seed(rng_seed)
    start_tag, end_tag = default_thinking_tags(model_family)
    eos_ids = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, list):
            eos_ids.update(tokenizer.eos_token_id)
        else:
            eos_ids.add(int(tokenizer.eos_token_id))
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_ids.add(tid)

    end_think_ids = tokenizer.encode(end_tag, add_special_tokens=False)
    end_think_single = end_think_ids[0] if len(end_think_ids) == 1 else None
    inject_ids = tokenizer.encode(f"\n{end_tag}\n", add_special_tokens=False)

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    if not prompt_started_thinking:
        prompt_ids = prompt_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)

    ctrl = DualGateThinkingController(
        DualGateConfig(
            min_thinking_tokens=ckpt_stride,
            max_thinking_tokens=max_thinking_tokens,
            confirm_window=confirm_window,
            redundancy_threshold=tau1,
            confidence_threshold=tau2,
            mode="dual_gate" if mode == "online_dual_gate" else "full_cot",
            end_think_token=end_tag,
        )
    )

    drift_tracker.reset()
    drift_tracker.enabled = mode == "online_dual_gate"

    torch.cuda.synchronize()
    t_start = time.perf_counter()

    # 1. Prefill prompt once
    inp = torch.tensor([prompt_ids], dtype=torch.long, device="cuda:0")
    out = model(input_ids=inp, use_cache=True)
    past_kv = out.past_key_values
    next_tok = sample_next_token(out.logits[0, -1, :], gen)
    cur_seq_len = len(prompt_ids)

    think_token_ids: list[int] = []
    answer_token_ids: list[int] = []
    ch1_ms_total = 0.0
    ch2_ms_total = 0.0
    ckpt_idx = 0
    in_thinking = True
    stopped_early = False
    hit_eos = False

    # 2. Thinking phase (true live token-by-token KV-cache decoding)
    while in_thinking and len(think_token_ids) < max_thinking_tokens:
        if next_tok in eos_ids:
            hit_eos = True
            in_thinking = False
            break

        # Check natural </think>
        if end_think_single is not None and next_tok == end_think_single:
            think_token_ids.append(next_tok)
            cur_seq_len += 1
            out = model(
                input_ids=torch.tensor([[next_tok]], dtype=torch.long, device="cuda:0"),
                past_key_values=past_kv,
                use_cache=True,
            )
            past_kv = out.past_key_values
            next_tok = sample_next_token(out.logits[0, -1, :], gen)
            in_thinking = False
            ctrl.stats.stopped_reason = "natural_end_think"
            ctrl.stats.stopped_at_thinking_token = len(think_token_ids)
            break

        # Advance KV cache by 1 live token
        think_token_ids.append(next_tok)
        cur_seq_len += 1
        out = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_tok = sample_next_token(out.logits[0, -1, :], gen)

        # Check multi-token </think> suffix if applicable
        if end_think_single is None and len(think_token_ids) >= len(end_think_ids):
            if think_token_ids[-len(end_think_ids) :] == end_think_ids:
                in_thinking = False
                ctrl.stats.stopped_reason = "natural_end_think"
                ctrl.stats.stopped_at_thinking_token = len(think_token_ids)
                break

        ctrl.thinking_tokens = len(think_token_ids)

        if mode == "online_dual_gate" and (len(think_token_ids) % ckpt_stride == 0):
            # Online Gate-1 evaluation directly from live past_kv + drift tracker
            torch.cuda.synchronize()
            t_c1 = time.perf_counter()
            live_kv = extract_kv_from_cache(past_kv, probe.full_attn_layers)
            d_drift, s_drift = drift_tracker.snapshot_and_roll_segment()
            feats = compute_online_ch1_features(
                live_kv,
                d_drift,
                s_drift,
                probe.full_attn_layers,
                thinking_token_pos=len(think_token_ids),
                ckpt_idx=ckpt_idx,
            )
            x_vec = np.array([[feats[c] for c in ch1_bundle["cols"]]], dtype=np.float64)
            x_vec = np.nan_to_num(x_vec, nan=0.0, posinf=0.0, neginf=0.0)
            x_s = ch1_bundle["scaler"].transform(x_vec)
            p_raw = float(np.clip(ch1_bundle["clf"].predict_proba(x_s)[0, 1], 1e-6, 1.0 - 1e-6))
            ch1_logit = math.log(p_raw / (1.0 - p_raw))
            r_score = sigmoid_scalar(ch1_bundle["platt_slope"] * ch1_logit + ch1_bundle["platt_intercept"])
            torch.cuda.synchronize()
            ch1_ms_total += (time.perf_counter() - t_c1) * 1000.0
            ckpt_idx += 1

            def _call_live_ch2() -> float:
                nonlocal ch2_ms_total
                drift_tracker.enabled = False
                torch.cuda.synchronize()
                t_c2 = time.perf_counter()
                fkv = FrozenFullAttnKV(kv_by_layer=live_kv, seq_len=cur_seq_len)
                logit = float(probe.forward_from_kv(fkv, [cur_seq_len])[0].item())
                torch.cuda.synchronize()
                ch2_ms_total += (time.perf_counter() - t_c2) * 1000.0
                drift_tracker.enabled = True
                return sigmoid_scalar(ch2_platt[0] * logit + ch2_platt[1])

            dec = ctrl.evaluate_step(
                is_checkpoint=True,
                redundancy_fn=lambda: r_score,
                probe_confidence_fn=_call_live_ch2,
            )
            if dec.action == "early_stop":
                stopped_early = True
                in_thinking = False
                break

    # 3. If still in thinking (early_stop OR budget cap), inject \n</think>\n into live KV cache!
    drift_tracker.enabled = False
    if not hit_eos and (stopped_early or in_thinking):
        if in_thinking:
            ctrl.stats.stopped_reason = "budget_stop"
            ctrl.stats.stopped_at_thinking_token = len(think_token_ids)
        inj = torch.tensor([inject_ids], dtype=torch.long, device="cuda:0")
        out = model(input_ids=inj, past_key_values=past_kv, use_cache=True)
        past_kv = out.past_key_values
        next_tok = sample_next_token(out.logits[0, -1, :], gen, temperature=0.0)
        cur_seq_len += len(inject_ids)

    # 4. Decode final answer live from same KV cache (greedy for clean answer formatting)
    while not hit_eos and len(answer_token_ids) < max_answer_tokens:
        if next_tok in eos_ids:
            break
        answer_token_ids.append(next_tok)
        out = model(
            input_ids=torch.tensor([[next_tok]], dtype=torch.long, device="cuda:0"),
            past_key_values=past_kv,
            use_cache=True,
        )
        past_kv = out.past_key_values
        next_tok = int(out.logits[0, -1, :].argmax(dim=-1).item())

    torch.cuda.synchronize()
    wall_s = time.perf_counter() - t_start

    del past_kv, out
    think_text = tokenizer.decode(think_token_ids, skip_special_tokens=False)
    ans_text = tokenizer.decode(answer_token_ids, skip_special_tokens=True)
    # If model closed </think> naturally, ans_text holds the answer; otherwise fallback split
    if not ans_text.strip() and end_tag in think_text:
        parsed = parse_thinking_response(think_text, model_family=model_family, prompt_started_thinking=True)
        ans_text = parsed.answer_text
    pred_ans = extract_math_answer(ans_text)

    return {
        "mode": mode,
        "thinking_tokens": len(think_token_ids),
        "answer_tokens": len(answer_token_ids),
        "total_generated_tokens": len(think_token_ids) + len(answer_token_ids) + (len(inject_ids) if stopped_early else 0),
        "wall_seconds": round(wall_s, 3),
        "ch1_ms_total": round(ch1_ms_total, 2),
        "ch2_ms_total": round(ch2_ms_total, 2),
        "checkpoints_evaluated": ctrl.stats.checkpoints_evaluated,
        "gate1_hits": ctrl.stats.gate1_hits,
        "gate2_calls": ctrl.stats.gate2_calls,
        "risk_interceptions": ctrl.stats.risk_interceptions,
        "fail_closed_count": ctrl.stats.fail_closed_count,
        "stopped_reason": ctrl.stats.stopped_reason or "natural_end_think",
        "pred_answer": pred_ans,
    }


def select_stratified_problems(rollout_base: Path, n_gsm8k: int, n_math500: int) -> list[dict]:
    """Select deterministic stratified subset of untouched test problems (GSM8K + MATH-500 L1-L5)."""
    picked: list[dict] = []
    # GSM8K: evenly spaced across 200 core_eval traces
    g_traces = load_jsonl(rollout_base / "test_gsm8k" / "traces.jsonl")
    g_step = max(1, len(g_traces) // n_gsm8k)
    for i in range(0, len(g_traces), g_step):
        if len([p for p in picked if p["split"] == "test_gsm8k"]) >= n_gsm8k:
            break
        t = g_traces[i]
        picked.append({"split": "test_gsm8k", **t})

    # MATH-500: stratified across Levels 1..5
    m_traces = load_jsonl(rollout_base / "test_math500" / "traces.jsonl")
    by_lvl: dict[int, list[dict]] = {}
    for t in m_traces:
        lvl = int(t.get("level") or 3)
        by_lvl.setdefault(lvl, []).append(t)
    levels = sorted(by_lvl.keys())
    idx_per_lvl = {l: 0 for l in levels}
    m_picked = 0
    while m_picked < n_math500:
        progressed = False
        for l in levels:
            if m_picked >= n_math500:
                break
            if idx_per_lvl[l] < len(by_lvl[l]):
                picked.append({"split": "test_math500", **by_lvl[l][idx_per_lvl[l]]})
                idx_per_lvl[l] += 1
                m_picked += 1
                progressed = True
        if not progressed:
            break
    return picked


def main() -> None:
    args = parse_args()
    select_idle_gpu(
        args.gpu,
        allowed_indices=(0, 1, 2, 3),
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    print(f"[Online Closed-Loop] Loading {args.model} on GPU {args.gpu}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "")
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": "sdpa", "trust_remote_code": False}
    if model_type in ("qwen3_5", "gemma4"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(args.model, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    model = model.to("cuda:0")
    model.eval()

    probe = HybridActiveKVProbe(model, rank=8, alpha=16.0, head_dims=(128, 64))
    probe.eval()
    ckpt_dir = Path(args.ckpt_dir)
    st = torch.load(ckpt_dir / f"seed_{args.seed}_probe.pt", map_location="cpu", weights_only=True)
    probe.load_state_dict_trainable(st)

    rollout_base = Path(args.rollout_base)
    ch1_bundle = fit_ch1_plan_c(Path(args.train_sig_dir), Path(args.cal_sig_dir), rollout_base, probe.full_attn_layers)
    ch2_platt = fit_ch2_platt(ckpt_dir, args.seed)

    print("[Part 1] Running Fixed-Prefix Replay-Online Equivalence & Future-Invariance Audit...", flush=True)
    part1 = run_part1_equivalence_audit(
        model=model,
        tokenizer=tokenizer,
        probe=probe,
        ckpt_dir=ckpt_dir,
        rollout_base=rollout_base,
        seed=args.seed,
        ch2_platt=ch2_platt,
        tau2=args.tau2,
        model_family=args.model_family,
    )
    print(
        f"[Part 1 DONE] n={part1['n_traces_audited']} | "
        f"future_invariance_max={part1['future_invariance_max_abs_logit_diff']} | "
        f"live_vs_offline_max={part1['live_vs_offline_max_abs_logit_diff']} | "
        f"gate2_agree={part1['gate2_decision_agreement_rate']}",
        flush=True,
    )

    print("[Part 2] Running True Online Closed-Loop Live Generation Benchmark...", flush=True)
    problems = select_stratified_problems(rollout_base, args.n_gsm8k, args.n_math500)
    per_problem = []

    with LiveLayerDriftTracker(probe.layers, probe.full_attn_layers) as tracker:
        # Warmup 1 short call to eliminate first-kernel JIT skew
        _ = run_live_generation_one(
            model=model,
            tokenizer=tokenizer,
            probe=probe,
            drift_tracker=tracker,
            ch1_bundle=ch1_bundle,
            ch2_platt=ch2_platt,
            prompt_text=problems[0]["prompt_text"],
            prompt_started_thinking=bool(problems[0]["prompt_started_thinking"]),
            mode="online_dual_gate",
            model_family=args.model_family,
            ckpt_stride=args.ckpt_stride,
            max_thinking_tokens=160,
            max_answer_tokens=16,
            confirm_window=args.confirm_window,
            tau1=args.tau1,
            tau2=args.tau2,
        )
        torch.cuda.empty_cache()

        for idx, prob in enumerate(problems, 1):
            ref = prob.get("reference_answer")
            prob_seed = 42 + idx
            res_full = run_live_generation_one(
                model=model,
                tokenizer=tokenizer,
                probe=probe,
                drift_tracker=tracker,
                ch1_bundle=ch1_bundle,
                ch2_platt=ch2_platt,
                prompt_text=prob["prompt_text"],
                prompt_started_thinking=bool(prob["prompt_started_thinking"]),
                mode="full_cot",
                model_family=args.model_family,
                ckpt_stride=args.ckpt_stride,
                max_thinking_tokens=args.max_thinking_tokens,
                max_answer_tokens=args.max_answer_tokens,
                confirm_window=args.confirm_window,
                tau1=args.tau1,
                tau2=args.tau2,
                rng_seed=prob_seed,
            )
            res_online = run_live_generation_one(
                model=model,
                tokenizer=tokenizer,
                probe=probe,
                drift_tracker=tracker,
                ch1_bundle=ch1_bundle,
                ch2_platt=ch2_platt,
                prompt_text=prob["prompt_text"],
                prompt_started_thinking=bool(prob["prompt_started_thinking"]),
                mode="online_dual_gate",
                model_family=args.model_family,
                ckpt_stride=args.ckpt_stride,
                max_thinking_tokens=args.max_thinking_tokens,
                max_answer_tokens=args.max_answer_tokens,
                confirm_window=args.confirm_window,
                tau1=args.tau1,
                tau2=args.tau2,
                rng_seed=prob_seed,
            )
            res_full["correct"] = bool(answers_equivalent(res_full["pred_answer"], ref))
            res_online["correct"] = bool(answers_equivalent(res_online["pred_answer"], ref))
            per_problem.append(
                {
                    "split": prob["split"],
                    "sample_id": prob["sample_id"],
                    "level": prob.get("level"),
                    "reference_answer": ref,
                    "full_cot": res_full,
                    "online_dual_gate": res_online,
                }
            )
            print(
                f"  [{idx:02d}/{len(problems)}] {prob['split']:12s} {prob['sample_id']:20s} | "
                f"Full: ok={int(res_full['correct'])} tok={res_full['total_generated_tokens']:4d} {res_full['wall_seconds']:5.1f}s | "
                f"OnlineDG: ok={int(res_online['correct'])} tok={res_online['total_generated_tokens']:4d} {res_online['wall_seconds']:5.1f}s "
                f"(g2={res_online['gate2_calls']}, {res_online['stopped_reason']})",
                flush=True,
            )
            torch.cuda.empty_cache()

    def agg(rows: list[dict]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {}
        full_acc = float(np.mean([r["full_cot"]["correct"] for r in rows]))
        dg_acc = float(np.mean([r["online_dual_gate"]["correct"] for r in rows]))
        full_tok = float(np.mean([r["full_cot"]["total_generated_tokens"] for r in rows]))
        dg_tok = float(np.mean([r["online_dual_gate"]["total_generated_tokens"] for r in rows]))
        full_thk = float(np.mean([r["full_cot"]["thinking_tokens"] for r in rows]))
        dg_thk = float(np.mean([r["online_dual_gate"]["thinking_tokens"] for r in rows]))
        full_wall = float(sum(r["full_cot"]["wall_seconds"] for r in rows))
        dg_wall = float(sum(r["online_dual_gate"]["wall_seconds"] for r in rows))
        tot_ckpts = sum(r["online_dual_gate"]["checkpoints_evaluated"] for r in rows)
        tot_g2 = sum(r["online_dual_gate"]["gate2_calls"] for r in rows)
        tot_c1_ms = sum(r["online_dual_gate"]["ch1_ms_total"] for r in rows)
        tot_c2_ms = sum(r["online_dual_gate"]["ch2_ms_total"] for r in rows)
        return {
            "n_problems": n,
            "full_cot_acc": round(full_acc, 4),
            "online_dual_gate_acc": round(dg_acc, 4),
            "delta_acc_pp": round((dg_acc - full_acc) * 100.0, 2),
            "full_cot_avg_thinking_tokens": round(full_thk, 1),
            "online_dg_avg_thinking_tokens": round(dg_thk, 1),
            "thinking_token_saving_pct": round((1.0 - dg_thk / max(1.0, full_thk)) * 100.0, 2),
            "full_cot_avg_total_tokens": round(full_tok, 1),
            "online_dg_avg_total_tokens": round(dg_tok, 1),
            "total_token_saving_pct": round((1.0 - dg_tok / max(1.0, full_tok)) * 100.0, 2),
            "full_cot_total_wall_s": round(full_wall, 2),
            "online_dg_total_wall_s": round(dg_wall, 2),
            "live_wall_speedup_x": round(full_wall / max(1e-6, dg_wall), 3),
            "avg_gate2_calls_per_problem": round(tot_g2 / n, 2),
            "avg_ch1_ms_per_ckpt": round(tot_c1_ms / max(1, tot_ckpts), 2),
            "avg_ch2_ms_per_call": round(tot_c2_ms / max(1, tot_g2), 2),
            "avg_probe_overhead_ms_per_problem": round((tot_c1_ms + tot_c2_ms) / n, 2),
            "probe_overhead_pct_of_online_wall": round(((tot_c1_ms + tot_c2_ms) / 1000.0) / max(1e-6, dg_wall) * 100.0, 3),
            "total_fail_closed": sum(r["online_dual_gate"]["fail_closed_count"] for r in rows),
            "total_risk_interceptions": sum(r["online_dual_gate"]["risk_interceptions"] for r in rows),
        }

    summary = {
        "experiment_id": args.experiment_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "single_model_seed": args.seed,
        "config": {
            "ckpt_stride": args.ckpt_stride,
            "confirm_window": args.confirm_window,
            "tau1": args.tau1,
            "tau2": args.tau2,
            "max_thinking_tokens": args.max_thinking_tokens,
            "max_answer_tokens": args.max_answer_tokens,
            "fail_closed": True,
            "decoding": "paired_on_policy_T0.6_topp0.95_topk20_live_incremental_kv_reuse",
        },
        "part1_equivalence_and_causality": part1,
        "part2_online_closed_loop": {
            "overall": agg(per_problem),
            "test_gsm8k": agg([r for r in per_problem if r["split"] == "test_gsm8k"]),
            "test_math500": agg([r for r in per_problem if r["split"] == "test_math500"]),
            "per_problem": per_problem,
        },
    }

    out_dir = Path(args.output_dir) / args.experiment_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "result.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== PART 2 SUMMARY ===", flush=True)
    print(json.dumps(summary["part2_online_closed_loop"]["overall"], indent=2), flush=True)
    print(f"Saved -> {out_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
