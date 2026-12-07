"""Read-only single-pass internal-state signal collector for Chapter 3 (Section 3.2).

Uses a zero-perturbation wrapper around PyTorch SDPA (`ALL_ATTENTION_FUNCTIONS`) so that:
- Main attention output is computed by native SDPA (bit-exact zero perturbation, O(T) memory).
- Exact causal attention entropy, relative KV norms, and block-level history cache max
  similarity are computed ONLY at the selected checkpoint token positions (M <= 16), avoiding
  O(T^2) attention matrix materialization even at 8K-10K sequence lengths.
- Works uniformly across hybrid-attention architectures (Qwen3.5 Gated DeltaNet + Full Attn,
  Gemma 4 Sliding Window + Full Attn) and standard full-attention transformers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Callable, Sequence


@dataclass
class TraceSignalBundle:
    """Extracted per-checkpoint features for one reasoning trace."""

    checkpoint_positions: list[int]  # absolute token indices in full sequence
    thinking_token_positions: list[int]  # 1-based token positions within thinking segment
    full_attn_layers: list[int]
    per_checkpoint_features: list[dict[str, float]]
    # Optional compact float16 hidden state matrix [M, hidden_size] from the deepest anchor layer
    deep_hidden_states: Any = None


def repeat_kv_heads(x, n_rep: int):
    """Repeat K/V heads [B, H_kv, T, D] -> [B, H_kv * n_rep, T, D] for GQA."""
    if n_rep == 1:
        return x
    bsz, n_kv, slen, head_dim = x.shape
    return x[:, :, None, :, :].expand(bsz, n_kv, n_rep, slen, head_dim).reshape(bsz, n_kv * n_rep, slen, head_dim)


def compute_exact_checkpoint_attn_signals(
    query_states,
    key_states,
    value_states,
    checkpoint_positions: Sequence[int],
    *,
    scaling: float,
    kv_norm_window: int = 32,
    cache_block_size: int = 32,
    exclude_recent_blocks: int = 1,
    eps: float = 1e-9,
) -> list[dict[str, float]]:
    """Compute exact attention entropy, relative KV norms, and block cache max similarity.

    Args:
        query_states: [1, H, T, D] post-RoPE query tensor.
        key_states: [1, H_kv, T, D] post-RoPE key tensor.
        value_states: [1, H_kv, T, D] value tensor.
        checkpoint_positions: 0-based absolute token indices into [0, T-1].
        scaling: attention scale factor (typically 1 / sqrt(D)).
    Returns:
        List of feature dicts aligned with `checkpoint_positions`.
    """
    import torch

    with torch.no_grad():
        bsz, n_q, seq_len, _ = query_states.shape
        if bsz != 1:
            raise ValueError("Collector expects batch size 1 for exact per-trace extraction")
        n_kv = key_states.shape[1]
        n_rep = n_q // n_kv

        pos_list = [int(p) for p in checkpoint_positions]
        if not pos_list:
            return []
        if min(pos_list) < 0 or max(pos_list) >= seq_len:
            raise ValueError(f"Checkpoint positions {pos_list} out of range [0, {seq_len - 1}]")

        pos_idx = torch.tensor(pos_list, dtype=torch.long, device=query_states.device)

        # 1. Exact attention entropy ONLY for the M checkpoint query rows: [H, M, T]
        q_sel = query_states[0, :, pos_idx, :].float()  # [H, M, D]
        k_rep = repeat_kv_heads(key_states, n_rep)[0].float()  # [H, T, D]
        scores = torch.matmul(q_sel, k_rep.transpose(-1, -2)) * float(scaling)  # [H, M, T]

        # Apply exact causal mask: key index j > pos_m is masked to -inf
        t_arange = torch.arange(seq_len, device=query_states.device).unsqueeze(0)  # [1, T]
        causal_mask = t_arange > pos_idx.unsqueeze(1)  # [M, T]
        scores = scores.masked_fill(causal_mask.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)  # [H, M, T]
        raw_entropy = -(probs * torch.log(probs.clamp_min(eps))).sum(dim=-1)  # [H, M]

        # Length-normalize by log(max(pos_m + 1, 2))
        denom = torch.log(pos_idx.float().add(1.0).clamp_min(2.0)).unsqueeze(0)  # [1, M]
        norm_entropy = (raw_entropy / denom).clamp_min(0.0)  # [H, M]

        ent_mean = norm_entropy.mean(dim=0).cpu().tolist()
        ent_min = norm_entropy.min(dim=0).values.cpu().tolist()
        ent_max = norm_entropy.max(dim=0).values.cpu().tolist()
        ent_p90 = torch.quantile(norm_entropy, 0.90, dim=0).cpu().tolist()

        # 2. Exact K/V L2 norms and relative ratio vs preceding sliding window W_r
        k_norms = key_states[0].float().norm(dim=-1).mean(dim=0)  # [T]
        v_norms = value_states[0].float().norm(dim=-1).mean(dim=0)  # [T]

        # 3. Block-level key summaries for history cache max cosine similarity S_max
        # Flatten heads into [T, H_kv * D] normalized block means for low-overhead page-aligned summaries
        k_flat = key_states[0].float().permute(1, 0, 2).reshape(seq_len, -1)  # [T, H_kv*D]
        num_full_blocks = seq_len // cache_block_size
        block_vecs = None
        if num_full_blocks > 0:
            trimmed = k_flat[: num_full_blocks * cache_block_size].view(num_full_blocks, cache_block_size, -1)
            b_mean = trimmed.mean(dim=1)  # [B, H_kv*D]
            block_vecs = b_mean / b_mean.norm(dim=-1, keepdim=True).clamp_min(eps)

        results: list[dict[str, float]] = []
        for m, pos in enumerate(pos_list):
            w_start = max(0, pos - kv_norm_window)
            k_cur = float(k_norms[pos].item())
            v_cur = float(v_norms[pos].item())
            if pos > w_start:
                k_ref = float(k_norms[w_start:pos].mean().item())
                v_ref = float(v_norms[w_start:pos].mean().item())
            else:
                k_ref, v_ref = k_cur, v_cur

            # Current local block summary ending at pos (inclusive)
            cur_start = max(0, pos - cache_block_size + 1)
            cur_vec = k_flat[cur_start : pos + 1].mean(dim=0)
            cur_vec = cur_vec / cur_vec.norm().clamp_min(eps)

            # Eligible historical full blocks strictly before local exclusion window
            cur_block_idx = pos // cache_block_size
            eligible_end = cur_block_idx - exclude_recent_blocks
            if block_vecs is not None and eligible_end > 0:
                sims = torch.mv(block_vecs[:eligible_end], cur_vec)
                s_max = float(sims.max().clamp(-1.0, 1.0).item())
            else:
                s_max = 0.0

            results.append(
                {
                    "attn_entropy_mean": float(ent_mean[m]),
                    "attn_entropy_min": float(ent_min[m]),
                    "attn_entropy_p90": float(ent_p90[m]),
                    "attn_entropy_max": float(ent_max[m]),
                    "k_norm_mean": k_cur,
                    "v_norm_mean": v_cur,
                    "k_norm_rel": k_cur / (k_ref + eps),
                    "v_norm_rel": v_cur / (v_ref + eps),
                    "cache_sim_max": s_max,
                }
            )
        return results


def get_text_layers_and_full_attn_indices(model) -> tuple[Any, list[int]]:
    """Locate decoder layers and identify full-attention layer indices across architectures."""
    text_model = getattr(model, "model", model)
    if hasattr(text_model, "language_model"):
        text_model = text_model.language_model
    layers = text_model.layers

    cfg = getattr(text_model, "config", None) or getattr(model, "config", None)
    if hasattr(cfg, "text_config") and cfg.text_config is not None:
        cfg = cfg.text_config
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types:
        full_indices = [i for i, lt in enumerate(layer_types) if lt == "full_attention"]
    else:
        full_indices = list(range(len(layers)))
    return layers, full_indices


class ReadOnlySignalCollector:
    """Context manager attaching zero-perturbation SDPA wrapper + layer drift hooks."""

    ATTN_IMPL_NAME = "sdpa_with_ckpt_signals"

    def __init__(
        self,
        model,
        *,
        full_attn_layers: Sequence[int] | None = None,
        kv_norm_window: int = 32,
        cache_block_size: int = 32,
        exclude_recent_blocks: int = 1,
    ):
        self.model = model
        self.layers, auto_full = get_text_layers_and_full_attn_indices(model)
        self.full_attn_layers = list(full_attn_layers) if full_attn_layers is not None else auto_full
        self.full_attn_set = set(self.full_attn_layers)
        self.kv_norm_window = kv_norm_window
        self.cache_block_size = cache_block_size
        self.exclude_recent_blocks = exclude_recent_blocks

        self._active_positions: list[int] = []
        self._layer_attn_stats: dict[int, list[dict[str, float]]] = {}
        self._layer_depth_drift: dict[int, list[float]] = {}
        self._layer_step_drift: dict[int, list[float]] = {}
        self._deep_hidden: Any = None
        self._hooks: list[Any] = []
        self._prev_attn_impl: str | None = None
        self._prev_sub_attn_impls: list[tuple[Any, str | None]] = []

    def _register_attention_wrapper(self) -> None:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
        collector_ref = self

        def wrapped_sdpa(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=0.0,
            scaling=None,
            is_causal=None,
            **kwargs,
        ):
            layer_idx = getattr(module, "layer_idx", None)
            if (
                collector_ref._active_positions
                and layer_idx is not None
                and layer_idx in collector_ref.full_attn_set
            ):
                eff_scale = scaling if scaling is not None else (1.0 / math.sqrt(query.shape[-1]))
                collector_ref._layer_attn_stats[layer_idx] = compute_exact_checkpoint_attn_signals(
                    query,
                    key,
                    value,
                    collector_ref._active_positions,
                    scaling=eff_scale,
                    kv_norm_window=collector_ref.kv_norm_window,
                    cache_block_size=collector_ref.cache_block_size,
                    exclude_recent_blocks=collector_ref.exclude_recent_blocks,
                )
            return sdpa_fn(
                module,
                query,
                key,
                value,
                attention_mask,
                dropout=dropout,
                scaling=scaling,
                is_causal=is_causal,
                **kwargs,
            )

        ALL_ATTENTION_FUNCTIONS[self.ATTN_IMPL_NAME] = wrapped_sdpa

    def __enter__(self) -> "ReadOnlySignalCollector":
        import torch
        import torch.nn.functional as F

        self._register_attention_wrapper()

        # Switch attention implementation on top config and text sub-config
        self._prev_attn_impl = getattr(self.model.config, "_attn_implementation", None)
        self.model.config._attn_implementation = self.ATTN_IMPL_NAME
        self._prev_sub_attn_impls = []
        for sub in (getattr(self.model, "model", None), getattr(getattr(self.model, "model", None), "language_model", None)):
            if sub is not None and hasattr(sub, "config"):
                self._prev_sub_attn_impls.append((sub.config, getattr(sub.config, "_attn_implementation", None)))
                sub.config._attn_implementation = self.ATTN_IMPL_NAME
        for layer in self.layers:
            attn = getattr(layer, "self_attn", None)
            if attn is not None and hasattr(attn, "config"):
                self._prev_sub_attn_impls.append((attn.config, getattr(attn.config, "_attn_implementation", None)))
                attn.config._attn_implementation = self.ATTN_IMPL_NAME

        deepest_anchor = self.full_attn_layers[-1]

        def make_layer_hook(l_idx: int):
            def hook(module, inputs, output):
                if not self._active_positions:
                    return
                with torch.no_grad():
                    h_in = inputs[0] if isinstance(inputs, tuple) else inputs
                    h_out = output[0] if isinstance(output, tuple) else output
                    pos_idx = torch.tensor(self._active_positions, dtype=torch.long, device=h_out.device)

                    # 1. Depth representation drift: 1 - cos(h_out[pos], h_in[pos])
                    in_sel = h_in[0, pos_idx, :].float()
                    out_sel = h_out[0, pos_idx, :].float()
                    cos_depth = F.cosine_similarity(out_sel, in_sel, dim=-1, eps=1e-9).clamp(-1.0, 1.0)
                    self._layer_depth_drift[l_idx] = (1.0 - cos_depth).cpu().tolist()

                    # 2. Step representation drift between consecutive checkpoint segment mean pools
                    seg_means = []
                    prev_p = 0
                    for p in self._active_positions:
                        seg = h_out[0, prev_p : p + 1, :].float().mean(dim=0)
                        seg_means.append(seg)
                        prev_p = p + 1
                    step_drifts = [0.0]
                    for k in range(1, len(seg_means)):
                        c = F.cosine_similarity(seg_means[k].unsqueeze(0), seg_means[k - 1].unsqueeze(0), dim=-1, eps=1e-9)
                        step_drifts.append(float(1.0 - c.clamp(-1.0, 1.0).item()))
                    self._layer_step_drift[l_idx] = step_drifts

                    # 3. Store compact checkpoint hidden states at deepest anchor layer
                    if l_idx == deepest_anchor:
                        self._deep_hidden = out_sel.to(torch.float16).cpu()

            return hook

        for l_idx in self.full_attn_layers:
            self._hooks.append(self.layers[l_idx].register_forward_hook(make_layer_hook(l_idx)))
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self._active_positions = []
        if self._prev_attn_impl is not None:
            self.model.config._attn_implementation = self._prev_attn_impl
        for cfg, prev in self._prev_sub_attn_impls:
            if prev is not None:
                cfg._attn_implementation = prev
        self._prev_sub_attn_impls.clear()

    def collect_for_sequence(
        self,
        input_ids,
        checkpoint_positions: Sequence[int],
        thinking_token_positions: Sequence[int],
        *,
        prompt_len: int,
    ) -> tuple[TraceSignalBundle, Any]:
        """Run one read-only forward pass and return extracted signals + checkpoint logits."""
        import torch

        self._active_positions = [int(p) for p in checkpoint_positions]
        self._layer_attn_stats = {}
        self._layer_depth_drift = {}
        self._layer_step_drift = {}
        self._deep_hidden = None

        with torch.no_grad():
            pos_idx = torch.tensor(self._active_positions, dtype=torch.long, device=input_ids.device)
            try:
                out = self.model(input_ids=input_ids, use_cache=False, logits_to_keep=pos_idx)
                ckpt_logits = out.logits[0].float()  # [M, V]
            except TypeError:
                out = self.model(input_ids=input_ids, use_cache=False)
                ckpt_logits = out.logits[0, pos_idx, :].float()  # [M, V]
            log_probs = torch.log_softmax(ckpt_logits, dim=-1)
            probs = torch.exp(log_probs)
            out_entropy = (-(probs * log_probs).sum(dim=-1)).cpu().tolist()
            top1_prob = probs.max(dim=-1).values.cpu().tolist()

        per_ckpt: list[dict[str, float]] = []
        for m, (abs_pos, think_pos) in enumerate(zip(self._active_positions, thinking_token_positions)):
            row: dict[str, float] = {
                "ckpt_idx": float(m),
                "abs_token_pos": float(abs_pos),
                "thinking_token_pos": float(think_pos),
                "prompt_len": float(prompt_len),
                "out_token_entropy": float(out_entropy[m]),
                "out_top1_prob": float(top1_prob[m]),
            }
            # Per-layer features + layer-averaged summaries
            ent_vals, krel_vals, vrel_vals, sim_vals, ddrift_vals, sdrift_vals = [], [], [], [], [], []
            for l_idx in self.full_attn_layers:
                astat = self._layer_attn_stats.get(l_idx, [None] * len(self._active_positions))[m]
                if astat is not None:
                    for k_name, v_val in astat.items():
                        row[f"L{l_idx}_{k_name}"] = v_val
                    ent_vals.append(astat["attn_entropy_mean"])
                    krel_vals.append(astat["k_norm_rel"])
                    vrel_vals.append(astat["v_norm_rel"])
                    sim_vals.append(astat["cache_sim_max"])
                if l_idx in self._layer_depth_drift:
                    dd = float(self._layer_depth_drift[l_idx][m])
                    row[f"L{l_idx}_depth_drift"] = dd
                    ddrift_vals.append(dd)
                if l_idx in self._layer_step_drift:
                    sd = float(self._layer_step_drift[l_idx][m])
                    row[f"L{l_idx}_step_drift"] = sd
                    sdrift_vals.append(sd)

            if ent_vals:
                row["mean_attn_entropy"] = sum(ent_vals) / len(ent_vals)
                row["mean_k_norm_rel"] = sum(krel_vals) / len(krel_vals)
                row["mean_v_norm_rel"] = sum(vrel_vals) / len(vrel_vals)
                row["mean_cache_sim_max"] = sum(sim_vals) / len(sim_vals)
            if ddrift_vals:
                row["mean_depth_drift"] = sum(ddrift_vals) / len(ddrift_vals)
            if sdrift_vals:
                row["mean_step_drift"] = sum(sdrift_vals) / len(sdrift_vals)
            per_ckpt.append(row)

        bundle = TraceSignalBundle(
            checkpoint_positions=list(self._active_positions),
            thinking_token_positions=[int(x) for x in thinking_token_positions],
            full_attn_layers=list(self.full_attn_layers),
            per_checkpoint_features=per_ckpt,
            deep_hidden_states=self._deep_hidden,
        )
        self._active_positions = []
        return bundle, ckpt_logits
