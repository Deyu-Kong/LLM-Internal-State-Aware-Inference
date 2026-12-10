"""Live vLLM 0.19.0 Internal-State-Aware Dynamic Draft-Length Controller for Qwen3.5-9B + MTP.

Implements Chapter 3, Section 3.3.3 (Equation eq:spec-k-opt, Algorithm 1) directly on top of
vLLM 0.19.0 V1 `GPUModelRunner` + `SpecDecodeBaseProposer` (`method="mtp"`):
  - Zero permanent modification to vLLM site-packages (clean runtime attach/detach hooks).
  - Zero extra backbone forward passes: reuses `hidden_states`, target `logits`,
    `num_rejected_tokens_gpu`, and per-step MTP draft `logits` already computed by vLLM.
  - 100% distribution-lossless: only selects per-request draft count k_r* in {0..K_max}
    and returns variable-length `list[list[int]]` to vLLM's native scheduler & rejection sampler.
  - Supports two modes:
      1. Telemetry collection (`mode="collect"`): runs fixed K_max and logs per-round
         (target internal states, spec history, draft-step confidences, ground-truth accepted_len).
      2. Live online control (`mode in {"fixed", "history_only", "draft_conf_only",
         "internal_state_only", "state_plus_draft"}`) with sliding-window negative-condition fallback.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Literal

import numpy as np
import torch


ControllerMode = Literal[
    "collect",
    "fixed",
    "history_only",
    "draft_conf_only",
    "internal_state_only",
    "state_plus_draft",
]


@dataclass
class RequestSpecState:
    prev_hidden: torch.Tensor | None = None
    ema_h_norm: float | None = None
    ema_accept_rate: float = 0.70
    ema_accepted_len: float = 1.5
    prev_drafted: int = 0
    prev_accepted: int = 0
    consec_zero_accept: int = 0
    consec_full_accept: int = 0
    round_idx: int = 0


@dataclass
class RuntimeStats:
    total_rounds: int = 0
    total_drafts_submitted: int = 0
    total_drafts_accepted: int = 0
    total_bonus_tokens: int = 0
    k_histogram: dict[int, int] = field(default_factory=dict)
    controller_ms_total: float = 0.0
    fallback_bypass_rounds: int = 0
    accepted_per_pos: dict[int, int] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        r = max(1, self.total_rounds)
        return {
            "total_rounds": self.total_rounds,
            "total_drafts_submitted": self.total_drafts_submitted,
            "total_drafts_accepted": self.total_drafts_accepted,
            "mean_k_selected": round(self.total_drafts_submitted / r, 3),
            "acceptance_rate": round(self.total_drafts_accepted / max(1, self.total_drafts_submitted), 4),
            "mean_tokens_per_round": round((self.total_drafts_accepted + self.total_bonus_tokens) / r, 4),
            "k_histogram": {str(k): v for k, v in sorted(self.k_histogram.items())},
            "controller_ms_total": round(self.controller_ms_total, 2),
            "controller_ms_per_round": round(self.controller_ms_total / r, 4),
            "fallback_bypass_rounds": self.fallback_bypass_rounds,
        }


@dataclass
class LinearSpecModel:
    """Compact frozen linear predictor (trained on train, calibrated on calibration) for fast GPU/CPU inference."""

    feature_names: list[str]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def predict_prob(self, feat_dict: dict[str, float]) -> float:
        x = np.array([float(feat_dict.get(k, 0.0)) for k in self.feature_names], dtype=np.float64)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        z = float(np.dot((x - self.mean) / np.where(self.scale == 0.0, 1.0, self.scale), self.coef) + self.intercept)
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LinearSpecModel":
        return cls(
            feature_names=list(d["feature_names"]),
            mean=np.array(d["mean"], dtype=np.float64),
            scale=np.array(d["scale"], dtype=np.float64),
            coef=np.array(d["coef"], dtype=np.float64),
            intercept=float(d["intercept"]),
        )


def compute_logits_confidence(logits_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute (top1_prob, margin_top1_top2, norm_entropy) on [N, V] logits with minimal overhead."""
    # Exact top-16 approximation for entropy avoids full 152k-vocab exp/log overhead in live path
    top_vals, _ = torch.topk(logits_2d.float(), k=min(16, logits_2d.shape[-1]), dim=-1)
    # Use logsumexp over full vocab for exact top-1 / top-2 probabilities
    lse = torch.logsumexp(logits_2d.float(), dim=-1, keepdim=True)
    top_probs = torch.exp(top_vals - lse)
    top1 = top_probs[:, 0].clamp(0.0, 1.0)
    top2 = top_probs[:, 1].clamp(0.0, 1.0) if top_probs.shape[1] > 1 else torch.zeros_like(top1)
    margin = (top1 - top2).clamp(0.0, 1.0)
    # Top-16 exact + uniform-tail entropy normalized by log(V) -> exact 1.0 on uniform, 0.0 on one-hot!
    k_top = top_probs.shape[-1]
    vocab_size = max(k_top + 1, int(logits_2d.shape[-1]))
    tail = (1.0 - top_probs.sum(dim=-1)).clamp(min=1e-9)
    ent = -(top_probs.clamp(min=1e-9) * torch.log(top_probs.clamp(min=1e-9))).sum(dim=-1)
    ent = ent - tail * torch.log((tail / float(vocab_size - k_top)).clamp(min=1e-12))
    norm_ent = (ent / math.log(float(vocab_size))).clamp(0.0, 1.0)
    return top1, margin, norm_ent


def geometric_expected_tokens(k: int, p: float) -> float:
    if k <= 0:
        return 1.0
    p = max(0.0, min(0.9999, float(p)))
    return (1.0 - p ** (k + 1)) / (1.0 - p)


def select_optimal_k(
    p_accept: float,
    costs_ms: dict[int, float],
    k_candidates: list[int],
) -> int:
    best_k = 0
    best_tps = -1.0
    for k in k_candidates:
        c = costs_ms.get(k, 1.0 + 0.15 * k)
        tps = geometric_expected_tokens(k, p_accept) / max(1e-6, c)
        if tps > best_tps:
            best_tps = tps
            best_k = k
    return best_k


class DynamicMTPControllerPlugin:
    """Attaches non-invasively to an in-process vLLM 0.19.0 LLM engine (`VLLM_ENABLE_V1_MULTIPROCESSING=0`)."""

    def __init__(
        self,
        *,
        mode: ControllerMode = "fixed",
        k_max: int = 5,
        fixed_k: int = 2,
        costs_by_k: dict[int, float] | None = None,
        draft_conf_threshold: float = 0.65,
        cum_conf_threshold: float = 0.35,
        state_model: LinearSpecModel | None = None,
        step_models: dict[int, LinearSpecModel] | None = None,
        enable_negative_fallback: bool = True,
        fallback_window: int = 24,
        fallback_min_accept_rate: float = 0.25,
        batch_align: bool = True,
        collect_max_rows: int = 25000,
    ):
        self.mode = mode
        self.k_max = int(k_max)
        self.fixed_k = int(fixed_k)
        self.costs_by_k = dict(costs_by_k) if costs_by_k else {k: 1.0 + 0.14 * k for k in range(k_max + 1)}
        self.draft_conf_threshold = float(draft_conf_threshold)
        self.cum_conf_threshold = float(cum_conf_threshold)
        self.state_model = state_model
        self.step_models = step_models or {}
        self.enable_negative_fallback = enable_negative_fallback
        self.fallback_window = fallback_window
        self.fallback_min_accept_rate = fallback_min_accept_rate
        self.batch_align = bool(batch_align)
        self.collect_max_rows = collect_max_rows

        self.req_states: dict[str, RequestSpecState] = {}
        self.stats = RuntimeStats()
        self.collected_rows: list[dict[str, Any]] = []
        self._pending_collect: dict[str, dict[str, Any]] = {}
        self._last_target_signals: dict[str, dict[str, float]] = {}
        self._recent_accept_rates: deque[float] = deque(maxlen=fallback_window)
        self._fallback_cooldown: int = 0
        self._active_domain_tag: str = "unknown"
        self._orig_sample: Any = None
        self._orig_propose: Any = None
        self._runner: Any = None

    def set_domain_tag(self, tag: str) -> None:
        self._active_domain_tag = tag

    def reset_stats(self) -> None:
        self.req_states.clear()
        self.stats = RuntimeStats()
        self._pending_collect.clear()
        self._last_target_signals.clear()
        self._recent_accept_rates.clear()
        self._fallback_cooldown = 0

    @staticmethod
    def find_model_runner(llm: Any) -> Any:
        """Locate in-process GPUModelRunner inside vLLM V1 LLM instance."""
        engine = getattr(llm, "llm_engine", llm)
        core_client = getattr(engine, "engine_core", None)
        if core_client is None:
            raise RuntimeError("Could not locate engine_core on LLM instance")
        core = getattr(core_client, "engine_core", core_client)
        executor = getattr(core, "model_executor", None)
        if executor is None:
            raise RuntimeError("Could not locate model_executor; set VLLM_ENABLE_V1_MULTIPROCESSING=0")
        worker = getattr(executor, "driver_worker", None)
        if worker is None:
            workers = getattr(executor, "workers", None)
            if workers:
                worker = workers[0]
        if worker is None:
            raise RuntimeError("Could not locate driver_worker")
        # WorkerWrapperBase wraps actual GPUWorker in `.worker`
        if hasattr(worker, "worker"):
            worker = worker.worker
        runner = getattr(worker, "model_runner", None)
        if runner is None:
            raise RuntimeError("Could not locate model_runner on worker")
        return runner

    def attach(self, llm: Any) -> None:
        runner = self.find_model_runner(llm)
        self._runner = runner
        self._orig_sample = runner._sample
        self._orig_propose = runner.propose_draft_token_ids
        plugin = self

        def wrapped_sample(logits: torch.Tensor | None, spec_decode_metadata: Any):
            sampler_output = plugin._orig_sample(logits, spec_decode_metadata)
            if logits is not None and logits.numel() > 0:
                plugin._observe_target_step(runner, logits, spec_decode_metadata, sampler_output)
            return sampler_output

        def wrapped_propose(
            scheduler_output: Any,
            sampled_token_ids: Any,
            sampling_metadata: Any,
            hidden_states: torch.Tensor,
            sample_hidden_states: torch.Tensor,
            aux_hidden_states: Any,
            spec_decode_metadata: Any,
            common_attn_metadata: Any,
            slot_mappings: Any,
        ):
            return plugin._propose_dynamic(
                runner=runner,
                scheduler_output=scheduler_output,
                sampled_token_ids=sampled_token_ids,
                sampling_metadata=sampling_metadata,
                hidden_states=hidden_states,
                sample_hidden_states=sample_hidden_states,
                aux_hidden_states=aux_hidden_states,
                spec_decode_metadata=spec_decode_metadata,
                common_attn_metadata=common_attn_metadata,
                slot_mappings=slot_mappings,
            )

        runner._sample = wrapped_sample
        runner.propose_draft_token_ids = wrapped_propose

    def detach(self) -> None:
        if self._runner is not None:
            if self._orig_sample is not None:
                self._runner._sample = self._orig_sample
            if self._orig_propose is not None:
                self._runner.propose_draft_token_ids = self._orig_propose
        self._runner = None

    def _observe_target_step(
        self,
        runner: Any,
        logits: torch.Tensor,
        spec_decode_metadata: Any,
        sampler_output: Any,
    ) -> None:
        """Record target logit confidence and close out previous round's accepted count."""
        req_ids = list(runner.input_batch.req_ids)
        if not req_ids:
            return
        with torch.no_grad():
            # Determine last-accepted token logit index per request
            sampled = sampler_output.sampled_token_ids
            if torch.is_tensor(sampled):
                sampled_cpu = sampled.cpu().tolist()
            else:
                sampled_cpu = sampled

            num_drafts_list = (
                list(spec_decode_metadata.num_draft_tokens)
                if spec_decode_metadata is not None
                else [0] * len(req_ids)
            )
            offset = 0
            bonus_indices = []
            accepted_counts = []
            for i, req_id in enumerate(req_ids):
                nd = int(num_drafts_list[i]) if i < len(num_drafts_list) else 0
                row = sampled_cpu[i] if i < len(sampled_cpu) else []
                # Valid tokens in row (exclude -1 padding)
                valid_cnt = sum(1 for t in row if int(t) >= 0) if isinstance(row, list) else 1
                n_acc = max(0, valid_cnt - 1) if nd > 0 else 0
                accepted_counts.append((nd, n_acc))
                # Bonus token sits at offset + n_acc (clamped to logits size)
                idx = min(offset + n_acc, logits.shape[0] - 1)
                bonus_indices.append(idx)
                offset += nd + 1

            idx_t = torch.tensor(bonus_indices, dtype=torch.long, device=logits.device)
            top1, margin, ent = compute_logits_confidence(logits[idx_t])
            top1_l = top1.cpu().tolist()
            margin_l = margin.cpu().tolist()
            ent_l = ent.cpu().tolist()

            for i, req_id in enumerate(req_ids):
                nd, n_acc = accepted_counts[i]
                st = self.req_states.setdefault(req_id, RequestSpecState())
                if nd > 0:
                    acc_rate = n_acc / float(nd)
                    st.prev_drafted = nd
                    st.prev_accepted = n_acc
                    st.ema_accept_rate = 0.3 * acc_rate + 0.7 * st.ema_accept_rate
                    st.ema_accepted_len = 0.3 * n_acc + 0.7 * st.ema_accepted_len
                    st.consec_zero_accept = (st.consec_zero_accept + 1) if n_acc == 0 else 0
                    st.consec_full_accept = (st.consec_full_accept + 1) if n_acc == nd else 0
                    self.stats.total_drafts_accepted += n_acc
                    self._recent_accept_rates.append(acc_rate)
                    for pos in range(n_acc):
                        self.stats.accepted_per_pos[pos] = self.stats.accepted_per_pos.get(pos, 0) + 1
                    # Finalize collected telemetry row from previous round!
                    pend = self._pending_collect.pop(req_id, None)
                    if pend is not None and len(self.collected_rows) < self.collect_max_rows:
                        pend["y_accepted_len"] = int(n_acc)
                        pend["y_drafted_k"] = int(nd)
                        for j in range(nd):
                            pend[f"y_acc_pos{j}"] = int(n_acc > j)
                        self.collected_rows.append(pend)
                self.stats.total_bonus_tokens += 1
                self._last_target_signals[req_id] = {
                    "target_top1_prob": float(top1_l[i]),
                    "target_margin": float(margin_l[i]),
                    "target_entropy": float(ent_l[i]),
                }

    def _extract_target_hidden_features(
        self,
        req_ids: list[str],
        target_hidden_states: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        common_attn_metadata: Any,
    ) -> list[dict[str, float]]:
        """Extract zero-extra-forward target internal-state features per request."""
        batch_size = len(req_ids)
        if token_indices_to_sample is not None:
            idxs = token_indices_to_sample[:batch_size]
        else:
            # Last token of each request from query_start_loc
            qsl = common_attn_metadata.query_start_loc
            idxs = (qsl[1 : batch_size + 1] - 1).clamp(0, target_hidden_states.shape[0] - 1)

        h_sel = target_hidden_states[idxs].float()  # [B, D]
        norms = h_sel.norm(dim=-1).cpu().tolist()
        feats_list: list[dict[str, float]] = []
        for i, req_id in enumerate(req_ids):
            st = self.req_states.setdefault(req_id, RequestSpecState())
            h_cur = h_sel[i]
            h_norm = float(norms[i])
            if st.prev_hidden is not None:
                cos = float(
                    torch.nn.functional.cosine_similarity(
                        h_cur.unsqueeze(0), st.prev_hidden.unsqueeze(0), dim=-1, eps=1e-9
                    )
                    .clamp(-1.0, 1.0)
                    .item()
                )
                step_drift = 1.0 - cos
            else:
                step_drift = 0.20
            if st.ema_h_norm is not None:
                norm_ratio = h_norm / max(1e-6, st.ema_h_norm)
                st.ema_h_norm = 0.25 * h_norm + 0.75 * st.ema_h_norm
            else:
                norm_ratio = 1.0
                st.ema_h_norm = h_norm
            st.prev_hidden = h_cur.detach().clone()

            tsig = self._last_target_signals.get(
                req_id, {"target_top1_prob": 0.5, "target_margin": 0.2, "target_entropy": 0.5}
            )
            feat = {
                "h_norm": h_norm,
                "h_step_drift": step_drift,
                "h_norm_ratio": norm_ratio,
                "target_top1_prob": tsig["target_top1_prob"],
                "target_margin": tsig["target_margin"],
                "target_entropy": tsig["target_entropy"],
                "prev_accepted": float(st.prev_accepted),
                "prev_drafted": float(st.prev_drafted),
                "prev_accept_rate": float(st.prev_accepted / max(1, st.prev_drafted)) if st.prev_drafted > 0 else 0.7,
                "ema_accept_rate": float(st.ema_accept_rate),
                "ema_accepted_len": float(st.ema_accepted_len),
                "consec_zero_accept": float(st.consec_zero_accept),
                "consec_full_accept": float(st.consec_full_accept),
                "batch_size": float(batch_size),
                "round_idx": float(st.round_idx),
            }
            st.round_idx += 1
            feats_list.append(feat)
        return feats_list

    def _decide_pre_draft_caps(self, feats_list: list[dict[str, float]]) -> list[int]:
        """Decide per-request pre-draft maximum K (can be 0 to skip drafting completely!)."""
        k_cands = list(range(0, self.k_max + 1))
        # Negative-condition sliding-window auto-fallback check
        if (
            self.enable_negative_fallback
            and self.mode not in ("collect", "fixed")
            and len(self._recent_accept_rates) >= self.fallback_window
        ):
            mean_acc = sum(self._recent_accept_rates) / len(self._recent_accept_rates)
            if mean_acc < self.fallback_min_accept_rate:
                self._fallback_cooldown = 8
        if self._fallback_cooldown > 0:
            self._fallback_cooldown -= 1
            self.stats.fallback_bypass_rounds += len(feats_list)
            return [0] * len(feats_list)

        caps: list[int] = []
        for f in feats_list:
            if self.mode == "collect":
                caps.append(self.k_max)
            elif self.mode == "fixed":
                caps.append(min(self.k_max, max(0, self.fixed_k)))
            elif self.mode == "draft_conf_only":
                caps.append(self.k_max)
            elif self.mode == "history_only":
                caps.append(select_optimal_k(f["ema_accept_rate"], self.costs_by_k, k_cands))
            elif self.mode == "internal_state_only":
                if self.state_model is not None:
                    # pre_draft_state_model predicts P(accepted >= 2) ≈ p^2 -> p_eff = sqrt(p_ge2)
                    p_ge2 = self.state_model.predict_prob(f)
                    p_hat = math.sqrt(max(0.0, min(1.0, p_ge2)))
                else:
                    p_hat = max(0.05, min(0.98, 0.55 * f["target_top1_prob"] + 0.35 * f["ema_accept_rate"] + 0.15 * (1.0 - f["h_step_drift"])))
                caps.append(select_optimal_k(p_hat, self.costs_by_k, k_cands))
            elif self.mode == "state_plus_draft":
                # Pre-draft gate can skip MTP completely (k=0) on hopeless tokens / compute-bound batches;
                # otherwise allow up to k_max and let exact intra-draft marginal-throughput criterion decide!
                if self.state_model is not None:
                    p_ge2 = self.state_model.predict_prob(f)
                    p_hat = math.sqrt(max(0.0, min(1.0, p_ge2)))
                else:
                    p_hat = f["ema_accept_rate"]
                k_pre = select_optimal_k(p_hat, self.costs_by_k, k_cands)
                caps.append(0 if k_pre == 0 else self.k_max)
            else:
                caps.append(self.k_max)
        if self.batch_align and len(caps) > 1 and self.mode in ("history_only", "internal_state_only", "state_plus_draft"):
            # Batch-level alignment (Chapter 3 §3.3.2): keep uniform q_len across batch so
            # hybrid Gated DeltaNet stays on its fast fused decode/verify kernel!
            k_aligned = int(round(sum(caps) / float(len(caps))))
            return [k_aligned] * len(caps)
        return caps

    def _propose_dynamic(
        self,
        *,
        runner: Any,
        scheduler_output: Any,
        sampled_token_ids: Any,
        sampling_metadata: Any,
        hidden_states: torch.Tensor,
        sample_hidden_states: torch.Tensor,
        aux_hidden_states: Any,
        spec_decode_metadata: Any,
        common_attn_metadata: Any,
        slot_mappings: Any,
    ) -> list[list[int]] | torch.Tensor:
        """Intercept MTP proposing: compute pre-draft caps, run ONLY needed MTP steps, return variable-len lists."""
        t0 = time.perf_counter()
        req_ids = list(runner.input_batch.req_ids)
        batch_size = len(req_ids)

        # Standard vLLM pre-propose bookkeeping (mirrors GPUModelRunner.propose_draft_token_ids for MTP)
        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        spec_config = runner.speculative_config
        drafter = runner.drafter

        if spec_config.disable_padded_drafter_batch:
            next_token_ids = drafter.prepare_next_token_ids_cpu(
                sampled_token_ids, runner.requests, runner.input_batch, scheduler_output.num_scheduled_tokens
            )
            valid_sampled_tokens_count = None
        else:
            next_token_ids, valid_sampled_tokens_count = drafter.prepare_next_token_ids_padded(
                sampled_token_ids, runner.requests, runner.input_batch, runner.discard_request_mask.gpu
            )
            runner._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)

        num_rejected_tokens_gpu = None
        if spec_decode_metadata is None:
            token_indices_to_sample = None
            target_token_ids = runner.input_ids.gpu[:num_scheduled_tokens]
            target_positions = runner._get_positions(num_scheduled_tokens)
            target_hidden_states = hidden_states[:num_scheduled_tokens]
        else:
            if spec_config.disable_padded_drafter_batch:
                token_indices_to_sample = None
                common_attn_metadata, token_indices = drafter.prepare_inputs(
                    common_attn_metadata, sampled_token_ids, spec_decode_metadata.num_draft_tokens
                )
                target_token_ids = runner.input_ids.gpu[token_indices]
                target_positions = runner._get_positions(token_indices)
                target_hidden_states = hidden_states[token_indices]
            else:
                common_attn_metadata, token_indices_to_sample, num_rejected_tokens_gpu = (
                    drafter.prepare_inputs_padded(
                        common_attn_metadata, spec_decode_metadata, valid_sampled_tokens_count
                    )
                )
                total_num_tokens = common_attn_metadata.num_actual_tokens
                target_token_ids = runner.input_ids.gpu[:total_num_tokens]
                target_positions = runner._get_positions(total_num_tokens)
                target_hidden_states = hidden_states[:total_num_tokens]

        feats_list = self._extract_target_hidden_features(
            req_ids, target_hidden_states, token_indices_to_sample, common_attn_metadata
        )
        pre_caps = self._decide_pre_draft_caps(feats_list)
        max_cap = max(pre_caps) if pre_caps else 0

        self.stats.controller_ms_total += (time.perf_counter() - t0) * 1000.0

        # FAST PATH: if all requests chose k=0, skip the entire MTP forward pass!
        if max_cap == 0:
            for _ in req_ids:
                self.stats.total_rounds += 1
                self.stats.k_histogram[0] = self.stats.k_histogram.get(0, 0) + 1
            return [[] for _ in range(batch_size)]

        # Run MTP drafting up to `max_cap` steps while capturing per-step draft confidence (zero extra matmul!)
        draft_ids_steps, draft_top1_steps, draft_ent_steps = self._run_mtp_steps_with_early_stop(
            drafter=drafter,
            runner=runner,
            scheduler_output=scheduler_output,
            target_token_ids=target_token_ids,
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            next_token_ids=next_token_ids,
            token_indices_to_sample=token_indices_to_sample,
            common_attn_metadata=common_attn_metadata,
            sampling_metadata=sampling_metadata,
            num_rejected_tokens_gpu=num_rejected_tokens_gpu,
            slot_mappings=slot_mappings,
            pre_caps=pre_caps,
            feats_list=feats_list,
        )

        # Build draft token lists & update stats / telemetry
        t1 = time.perf_counter()
        n_steps_ran = len(draft_ids_steps)
        chosen_ks: list[int] = []
        for i, req_id in enumerate(req_ids):
            k_i = min(pre_caps[i], n_steps_ran)
            if self.mode in ("draft_conf_only", "state_plus_draft") and k_i > 0:
                cum_raw = 1.0
                e_cur = 1.0
                chosen_k = 0
                for j in range(k_i):
                    p_j = draft_top1_steps[j][i]
                    e_j = draft_ent_steps[j][i]
                    cum_raw *= p_j
                    if self.mode == "draft_conf_only":
                        if p_j >= self.draft_conf_threshold and cum_raw >= self.cum_conf_threshold:
                            chosen_k = j + 1
                        else:
                            break
                    else:
                        # Exact closed-form Eq. (eq:spec-k-opt) marginal throughput criterion:
                        # step_models[j] directly outputs calibrated q_j = P(accepted_len >= j+1).
                        sm = self.step_models.get(j)
                        if sm is not None:
                            row_f = dict(feats_list[i])
                            row_f["draft_top1_prob"] = p_j
                            row_f["draft_entropy"] = e_j
                            row_f["cum_draft_conf"] = cum_raw
                            q_j = sm.predict_prob(row_f)
                        else:
                            q_j = cum_raw
                        c_prev = self.costs_by_k.get(j, self.costs_by_k.get(0, 40.0) * (1.0 + 0.12 * j))
                        c_next = self.costs_by_k.get(j + 1, c_prev * 1.08)
                        if (e_cur + q_j) / max(1e-6, c_next) > e_cur / max(1e-6, c_prev):
                            chosen_k = j + 1
                            e_cur += q_j
                        else:
                            break
                k_i = chosen_k
            chosen_ks.append(k_i)

        # Batch-level alignment (Chapter 3 §3.3.2): choose ONE batch-optimal uniform k_batch*
        # maximizing mean batch throughput E_batch[Delta n(k)] / c_hat(k, B) so hybrid GDN
        # stays 100% on the fast homogeneous decode/verify kernel (eliminates 2.35x varlen penalty)!
        if self.batch_align and batch_size > 1 and self.mode in ("draft_conf_only", "state_plus_draft"):
            if self.mode == "state_plus_draft":
                # Compute exact batch-average expected tokens for each k in 0..n_steps_ran
                best_kb = 0
                best_tps = -1.0
                cum_q_per_step = [0.0] * n_steps_ran
                for i in range(batch_size):
                    cum_raw = 1.0
                    for j in range(n_steps_ran):
                        p_j = draft_top1_steps[j][i]
                        e_j = draft_ent_steps[j][i]
                        cum_raw *= p_j
                        sm = self.step_models.get(j)
                        if sm is not None:
                            row_f = dict(feats_list[i])
                            row_f["draft_top1_prob"] = p_j
                            row_f["draft_entropy"] = e_j
                            row_f["cum_draft_conf"] = cum_raw
                            q_j = sm.predict_prob(row_f)
                        else:
                            q_j = cum_raw
                        cum_q_per_step[j] += q_j / float(batch_size)
                e_batch = 1.0
                for kb in range(n_steps_ran + 1):
                    if kb > 0:
                        e_batch += cum_q_per_step[kb - 1]
                    c_kb = self.costs_by_k.get(kb, self.costs_by_k.get(0, 40.0) * (1.0 + 0.12 * kb))
                    tps = e_batch / max(1e-6, c_kb)
                    if tps > best_tps:
                        best_tps = tps
                        best_kb = kb
                chosen_ks = [best_kb] * batch_size
            else:
                kb = int(round(sum(chosen_ks) / float(batch_size)))
                chosen_ks = [kb] * batch_size

        final_lists: list[list[int]] = []
        for i, req_id in enumerate(req_ids):
            k_i = chosen_ks[i]
            toks = [int(draft_ids_steps[j][i]) for j in range(k_i)]
            final_lists.append(toks)
            self.stats.total_rounds += 1
            self.stats.total_drafts_submitted += k_i
            self.stats.k_histogram[k_i] = self.stats.k_histogram.get(k_i, 0) + 1

            if self.mode == "collect" and len(self.collected_rows) < self.collect_max_rows:
                rec = dict(feats_list[i])
                rec["req_id"] = req_id
                rec["domain"] = self._active_domain_tag
                cum_p = 1.0
                for j in range(n_steps_ran):
                    p_j = draft_top1_steps[j][i]
                    cum_p *= p_j
                    rec[f"draft_top1_pos{j}"] = round(p_j, 5)
                    rec[f"draft_ent_pos{j}"] = round(draft_ent_steps[j][i], 5)
                    rec[f"draft_cum_pos{j}"] = round(cum_p, 5)
                self._pending_collect[req_id] = rec

        self.stats.controller_ms_total += (time.perf_counter() - t1) * 1000.0
        return final_lists

    def _run_mtp_steps_with_early_stop(
        self,
        *,
        drafter: Any,
        runner: Any,
        scheduler_output: Any,
        target_token_ids: torch.Tensor,
        target_positions: torch.Tensor,
        target_hidden_states: torch.Tensor,
        next_token_ids: torch.Tensor,
        token_indices_to_sample: torch.Tensor | None,
        common_attn_metadata: Any,
        sampling_metadata: Any,
        num_rejected_tokens_gpu: torch.Tensor | None,
        slot_mappings: Any,
        pre_caps: list[int],
        feats_list: list[dict[str, float]],
    ) -> tuple[list[list[int]], list[list[float]], list[list[float]]]:
        """Execute at most `max(pre_caps)` MTP steps, stopping the draft loop early when confidence drops!"""
        from vllm.forward_context import set_forward_context
        from vllm.v1.spec_decode.eagle import eagle_step_update_slot_mapping_and_metadata

        batch_size = common_attn_metadata.batch_size()
        max_cap = max(pre_caps)
        mm_embed_inputs = (
            runner._gather_mm_embeddings(scheduler_output, shift_computed_tokens=1)
            if runner.supports_mm_inputs and drafter.supports_mm_inputs
            else None
        )

        # --- Step 0 (first MTP pass) ---
        num_tokens, token_indices_to_sample, common_attn_metadata = drafter.set_inputs_first_pass(
            target_token_ids=target_token_ids,
            next_token_ids=next_token_ids,
            target_positions=target_positions,
            target_hidden_states=target_hidden_states,
            token_indices_to_sample=token_indices_to_sample,
            cad=common_attn_metadata,
            num_rejected_tokens_gpu=num_rejected_tokens_gpu,
        )
        per_layer_attn_metadata: dict[str, object] = {}
        for attn_group in drafter.draft_attn_groups:
            attn_metadata = attn_group.get_metadata_builder().build_for_drafting(
                common_attn_metadata=common_attn_metadata, draft_index=0
            )
            for layer_name in attn_group.layer_names:
                per_layer_attn_metadata[layer_name] = attn_metadata

        cudagraph_runtime_mode, num_input_tokens, num_tokens_across_dp = (
            drafter._determine_batch_execution_and_padding(num_tokens)
        )
        if drafter.supports_mm_inputs:
            mm_embeds, is_mm_embed = mm_embed_inputs or (None, None)
            drafter.inputs_embeds[:num_tokens] = drafter.model.embed_input_ids(
                drafter.input_ids[:num_tokens],
                multimodal_embeddings=mm_embeds,
                is_multimodal=is_mm_embed,
            )
            input_ids, inputs_embeds = None, drafter.inputs_embeds[:num_input_tokens]
        else:
            input_ids, inputs_embeds = drafter.input_ids[:num_input_tokens], None

        model_kwargs = {
            "input_ids": input_ids,
            "positions": drafter._get_positions(num_input_tokens),
            "inputs_embeds": inputs_embeds,
        }
        if drafter.pass_hidden_states_to_model:
            model_kwargs["hidden_states"] = drafter.hidden_states[:num_input_tokens]

        with set_forward_context(
            per_layer_attn_metadata,
            drafter.vllm_config,
            num_tokens=num_input_tokens,
            num_tokens_across_dp=num_tokens_across_dp,
            cudagraph_runtime_mode=cudagraph_runtime_mode,
            slot_mapping=drafter._get_slot_mapping(num_input_tokens, common_attn_metadata.slot_mapping),
        ):
            ret_hidden_states = drafter.model(**model_kwargs)
            if not drafter.model_returns_tuple():
                last_hidden_states = ret_hidden_states
                hidden_states = last_hidden_states
            else:
                last_hidden_states, hidden_states = ret_hidden_states

        sample_hidden_states = last_hidden_states[token_indices_to_sample]
        logits0 = drafter.model.compute_logits(sample_hidden_states)
        draft_ids_0 = logits0.argmax(dim=-1)
        top1_0, _, ent_0 = compute_logits_confidence(logits0)

        draft_ids_steps = [draft_ids_0.cpu().tolist()]
        draft_top1_steps = [top1_0.cpu().tolist()]
        draft_ent_steps = [ent_0.cpu().tolist()]

        if max_cap <= 1:
            return draft_ids_steps, draft_top1_steps, draft_ent_steps

        # Early-exit drafting check after step 0 (saves real MTP draft forwards!)
        if self.mode in ("draft_conf_only", "state_plus_draft"):
            cutoff0 = self.draft_conf_threshold if self.mode == "draft_conf_only" else 0.45
            if all(p < cutoff0 for p in draft_top1_steps[0]):
                return draft_ids_steps, draft_top1_steps, draft_ent_steps

        # --- Remaining MTP steps (1 .. max_cap - 1) ---
        positions = (
            drafter.mrope_positions[:, token_indices_to_sample]
            if drafter.uses_mrope
            else drafter.positions[token_indices_to_sample]
        )
        hidden_states = hidden_states[token_indices_to_sample]
        cudagraph_runtime_mode, input_batch_size, batch_size_across_dp = (
            drafter._determine_batch_execution_and_padding(batch_size)
        )
        common_attn_metadata.num_actual_tokens = batch_size
        common_attn_metadata.max_query_len = 1
        common_attn_metadata.query_start_loc = drafter.arange[: batch_size + 1]
        common_attn_metadata.query_start_loc_cpu = torch.from_numpy(
            drafter.token_arange_np[: batch_size + 1]
        ).clone()
        if drafter.num_speculative_tokens > 1 and num_rejected_tokens_gpu is not None:
            common_attn_metadata.seq_lens -= num_rejected_tokens_gpu
            common_attn_metadata._seq_lens_cpu = None
            common_attn_metadata._num_computed_tokens_cpu = None

        prev_ids_gpu = draft_ids_0
        for token_index in range(max_cap - 1):
            input_ids_step = prev_ids_gpu.int()
            positions_1d = positions[0] if drafter.uses_mrope else positions
            if drafter.uses_mrope:
                out_pos = drafter.mrope_positions[0, :batch_size]
            elif drafter.uses_xdrope_dim > 0 and drafter.draft_uses_xdrope_dim > 0:
                out_pos = drafter.xdrope_positions[0, :batch_size]
            else:
                out_pos = drafter.positions[:batch_size]
            eagle_step_update_slot_mapping_and_metadata(
                positions_1d=positions_1d,
                block_table_tensor=common_attn_metadata.block_table_tensor,
                seq_lens=common_attn_metadata.seq_lens,
                block_size=drafter.block_size,
                max_model_len=drafter.max_model_len,
                out_clamped_positions=out_pos,
                out_slot_mapping=drafter._slot_mapping_buffer[:input_batch_size],
                input_batch_size=input_batch_size,
            )
            common_attn_metadata.slot_mapping = drafter._slot_mapping_buffer[:batch_size]
            if drafter.uses_mrope:
                drafter.mrope_positions[1:, :batch_size] = drafter.mrope_positions[0, :batch_size]
                positions = drafter.mrope_positions[:, :batch_size]
            elif drafter.uses_xdrope_dim > 0 and drafter.draft_uses_xdrope_dim > 0:
                drafter.xdrope_positions[1:, :batch_size] = drafter.xdrope_positions[0, :batch_size]
                positions = drafter.xdrope_positions[0, :batch_size]
            else:
                positions = drafter.positions[:batch_size]

            common_attn_metadata.max_seq_len = min(common_attn_metadata.max_seq_len + 1, drafter.max_model_len)
            if common_attn_metadata._seq_lens_cpu is not None:
                common_attn_metadata._seq_lens_cpu += 1
            if common_attn_metadata._num_computed_tokens_cpu is not None:
                common_attn_metadata._num_computed_tokens_cpu += 1

            for attn_group in drafter.draft_attn_groups:
                attn_metadata = attn_group.get_metadata_builder().build_for_drafting(
                    common_attn_metadata=common_attn_metadata, draft_index=token_index + 1
                )
                for layer_name in attn_group.layer_names:
                    per_layer_attn_metadata[layer_name] = attn_metadata

            drafter.input_ids[:batch_size] = input_ids_step
            drafter.hidden_states[:batch_size] = hidden_states
            if drafter.supports_mm_inputs:
                drafter.inputs_embeds[:batch_size] = drafter.model.embed_input_ids(input_ids_step)
                in_ids, in_embeds = None, drafter.inputs_embeds[:input_batch_size]
            else:
                in_ids, in_embeds = drafter.input_ids[:input_batch_size], None

            step_kwargs = {
                "input_ids": in_ids,
                "positions": drafter._get_positions(input_batch_size),
                "inputs_embeds": in_embeds,
            }
            if drafter.pass_hidden_states_to_model:
                step_kwargs["hidden_states"] = drafter.hidden_states[:input_batch_size]

            with set_forward_context(
                per_layer_attn_metadata,
                drafter.vllm_config,
                num_tokens=input_batch_size,
                num_tokens_across_dp=batch_size_across_dp,
                cudagraph_runtime_mode=cudagraph_runtime_mode,
                slot_mapping=drafter._get_slot_mapping(input_batch_size),
            ):
                ret_h = drafter.model(**step_kwargs)
                if not drafter.model_returns_tuple():
                    last_h = ret_h
                    hidden_states = last_h[:batch_size]
                else:
                    last_h, h_next = ret_h
                    hidden_states = h_next[:batch_size]

            logits_j = drafter.model.compute_logits(last_h[:batch_size])
            prev_ids_gpu = logits_j.argmax(dim=-1)
            top1_j, _, ent_j = compute_logits_confidence(logits_j)

            draft_ids_steps.append(prev_ids_gpu.cpu().tolist())
            draft_top1_steps.append(top1_j.cpu().tolist())
            draft_ent_steps.append(ent_j.cpu().tolist())

            # Early-exit draft loop when marginal throughput turns non-positive!
            if self.mode in ("draft_conf_only", "state_plus_draft"):
                step_num = token_index + 2
                if self.batch_align and batch_size > 1:
                    cum_mean = 0.0
                    for b in range(batch_size):
                        cb = 1.0
                        for s_idx in range(len(draft_top1_steps)):
                            cb *= draft_top1_steps[s_idx][b]
                        cum_mean += cb / float(batch_size)
                    c_prev = self.costs_by_k.get(step_num - 1, 40.0 * (1.0 + 0.12 * (step_num - 1)))
                    c_next = self.costs_by_k.get(step_num, c_prev * 1.08)
                    min_q = (1.0 + 0.72 * (step_num - 1)) * (c_next - c_prev) / max(1e-6, c_prev)
                    cutoff = self.cum_conf_threshold if self.mode == "draft_conf_only" else max(0.20, min_q)
                    if cum_mean < cutoff:
                        break
                else:
                    still_alive = False
                    for b in range(batch_size):
                        if pre_caps[b] <= step_num:
                            continue
                        cum_b = 1.0
                        for s_idx in range(len(draft_top1_steps)):
                            cum_b *= draft_top1_steps[s_idx][b]
                        if self.mode == "draft_conf_only":
                            if draft_top1_steps[-1][b] >= self.draft_conf_threshold and cum_b >= self.cum_conf_threshold:
                                still_alive = True
                                break
                        else:
                            c_prev = self.costs_by_k.get(step_num - 1, 40.0 * (1.0 + 0.12 * (step_num - 1)))
                            c_next = self.costs_by_k.get(step_num, c_prev * 1.08)
                            min_q = (1.0 + 0.7 * (step_num - 1)) * (c_next - c_prev) / max(1e-6, c_prev)
                            if cum_b >= max(0.22, min_q):
                                still_alive = True
                                break
                    if not still_alive:
                        break

        return draft_ids_steps, draft_top1_steps, draft_ent_steps
