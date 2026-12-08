"""Bypass-isolated Channel 2 Active KV Probe for hybrid and full-attention LLMs.

Implements Chapter 3, Section 3.2.2 (Equation eq:gated-lora):
- 100% frozen base model weights.
- Context-gated Q/K/V LoRA attached ONLY to full-attention anchor layers
  (e.g. 8 layers [3,7,11,15,19,23,27,31] in Qwen3.5-9B; 7 layers [5,11,17,23,29,35,41]
  in Gemma-4-E4B-it; all layers in standard full-attention Transformers).
- Outside verification context (`gate == False`), main forward produces bit-exact
  identical logits and KV tensors (verified even after non-zero LoRA updates).
- Inside verification context (`gate == True`), a learnable probe embedding queries
  read-only frozen full-attention K/V caches across all checkpoints in parallel via
  strictly causal prefix-plus-own-probe attention masking, never writing back to the
  main generator cache.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
from typing import Any, Sequence

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

from state_inference.signals.collector import get_text_layers_and_full_attn_indices


class GatedLoRALinear(nn.Module):
    """Frozen linear projection plus context-gated low-rank branch (alpha / r * B A x)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, gate: ContextVar[bool]):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise ValueError(f"Expected nn.Linear, got {type(base).__name__}")
        if rank < 1 or rank > min(base.in_features, base.out_features):
            raise ValueError(f"Invalid LoRA rank {rank}")
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(rank)
        self.gate = gate
        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if self.gate.get():
            delta = (x.float() @ self.lora_a.T) @ self.lora_b.T
            out = out + (delta * self.scaling).to(out.dtype)
        return out


@dataclass(frozen=True)
class FrozenFullAttnKV:
    """Detached, read-only full-attention K/V cache captured during main pass."""

    kv_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]]
    seq_len: int

    def make_private_cache(self, full_attn_layers: Sequence[int]) -> DynamicCache:
        """Build a fresh private DynamicCache container holding detached K/V views.

        DynamicCache.update concatenates along seq dim into a brand-new tensor, so the
        stored original K/V tensors in `kv_by_layer` are never mutated in-place.
        """
        cache = DynamicCache()
        for l_idx in full_attn_layers:
            k, v = self.kv_by_layer[l_idx]
            cache.update(k, v, l_idx)
        return cache

    def to(self, device: torch.device | str) -> "FrozenFullAttnKV":
        """Copy frozen full-attention K/V tensors to target device (e.g. CPU RAM cache <-> GPU)."""
        return FrozenFullAttnKV(
            kv_by_layer={
                l_idx: (k.to(device, non_blocking=True), v.to(device, non_blocking=True))
                for l_idx, (k, v) in self.kv_by_layer.items()
            },
            seq_len=self.seq_len,
        )


def build_probe_attention_mask(
    seq_len: int,
    prefix_lengths: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Additive causal mask [1, 1, M, seq_len + M]: query m sees cached [0..p_m-1] + own key."""
    m = prefix_lengths.shape[0]
    device = prefix_lengths.device
    cached_idx = torch.arange(seq_len, device=device).unsqueeze(0)  # [1, T]
    allowed_cached = cached_idx < prefix_lengths.unsqueeze(1)  # [M, T]
    allowed_own = torch.eye(m, device=device, dtype=torch.bool)  # [M, M]
    allowed = torch.cat([allowed_cached, allowed_own], dim=-1)  # [M, T + M]
    mask = torch.zeros((1, 1, m, seq_len + m), device=device, dtype=dtype)
    return mask.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), torch.finfo(dtype).min)


class HybridActiveKVProbe(nn.Module):
    """Channel 2 bypass active KV probe over full-attention anchor layers."""

    CAPTURE_ATTN_NAME = "sdpa_capture_full_kv"

    def __init__(
        self,
        model: nn.Module,
        *,
        rank: int = 8,
        alpha: float = 16.0,
        head_dims: tuple[int, int] = (128, 64),
        full_attn_layers: Sequence[int] | None = None,
    ):
        super().__init__()
        self.model = model
        self.model.requires_grad_(False)
        self.model.eval()

        text_model = getattr(model, "model", model)
        if hasattr(text_model, "language_model"):
            text_model = text_model.language_model
        self.text_model = text_model

        self.layers, auto_full = get_text_layers_and_full_attn_indices(model)
        self.full_attn_layers = list(full_attn_layers) if full_attn_layers is not None else auto_full
        self.full_attn_set = set(self.full_attn_layers)
        self.rank = rank
        self.alpha = float(alpha)

        self._gate: ContextVar[bool] = ContextVar("hybrid_active_kv_probe_gate", default=False)
        self._lora_modules: list[GatedLoRALinear] = []
        for l_idx in self.full_attn_layers:
            attn = self.layers[l_idx].self_attn
            for proj_name in ("q_proj", "k_proj", "v_proj"):
                base_proj = getattr(attn, proj_name)
                wrapped = GatedLoRALinear(base_proj, rank=rank, alpha=alpha, gate=self._gate)
                setattr(attn, proj_name, wrapped)
                self._lora_modules.append(wrapped)

        emb_weight = model.get_input_embeddings().weight
        device = emb_weight.device
        cfg = getattr(text_model, "config", None) or getattr(model, "config", None)
        if hasattr(cfg, "text_config") and cfg.text_config is not None:
            cfg = cfg.text_config
        hidden_size = int(cfg.hidden_size)
        init_std = float(getattr(cfg, "initializer_range", 0.02))

        self.probe_embedding = nn.Parameter(
            torch.empty(hidden_size, device=device, dtype=torch.float32).normal_(std=init_std)
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, head_dims[0]),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(head_dims[0], head_dims[1]),
            nn.SiLU(),
            nn.Linear(head_dims[1], 1),
        ).to(device=device, dtype=torch.float32)

        self._capture_buf: dict[int, tuple[torch.Tensor, torch.Tensor]] | None = None

    def trainable_parameters(self) -> list[nn.Parameter]:
        params: list[nn.Parameter] = [self.probe_embedding]
        for m in self._lora_modules:
            params.extend([m.lora_a, m.lora_b])
        params.extend(list(self.head.parameters()))
        return params

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.trainable_parameters())

    def state_dict_trainable(self) -> dict[str, torch.Tensor]:
        state = {"probe_embedding": self.probe_embedding.detach().cpu().clone()}
        for i, m in enumerate(self._lora_modules):
            state[f"lora.{i}.a"] = m.lora_a.detach().cpu().clone()
            state[f"lora.{i}.b"] = m.lora_b.detach().cpu().clone()
        for k, v in self.head.state_dict().items():
            state[f"head.{k}"] = v.detach().cpu().clone()
        return state

    def load_state_dict_trainable(self, state: dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.probe_embedding.copy_(state["probe_embedding"].to(self.probe_embedding.device))
            for i, m in enumerate(self._lora_modules):
                m.lora_a.copy_(state[f"lora.{i}.a"].to(m.lora_a.device))
                m.lora_b.copy_(state[f"lora.{i}.b"].to(m.lora_b.device))
            head_sd = {k.removeprefix("head."): v for k, v in state.items() if k.startswith("head.")}
            self.head.load_state_dict(head_sd, strict=True)

    @contextmanager
    def _verification_context(self):
        """Activate gated LoRA and temporarily switch full-attn layers to eager for custom mask."""
        prev_impls: list[tuple[Any, str | None]] = []
        seen_cfgs: set[int] = set()
        for l_idx in self.full_attn_layers:
            attn = self.layers[l_idx].self_attn
            cfg = attn.config
            if id(cfg) not in seen_cfgs:
                seen_cfgs.add(id(cfg))
                prev_impls.append((cfg, getattr(cfg, "_attn_implementation", None)))
                cfg._attn_implementation = "eager"
        tok = self._gate.set(True)
        try:
            yield
        finally:
            self._gate.reset(tok)
            for cfg, prev in reversed(prev_impls):
                if prev is not None:
                    cfg._attn_implementation = prev

    @torch.no_grad()
    def capture_full_attn_kv(self, input_ids: torch.Tensor) -> FrozenFullAttnKV:
        """Run frozen main backbone (`gate=False`) and capture read-only full-attention K/V."""
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        sdpa_fn = ALL_ATTENTION_FUNCTIONS["sdpa"]
        captured: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        full_set = self.full_attn_set

        def capture_wrapper(module, query, key, value, attention_mask, dropout=0.0, scaling=None, is_causal=None, **kwargs):
            layer_idx = getattr(module, "layer_idx", None)
            if layer_idx is not None and layer_idx in full_set:
                captured[layer_idx] = (key.detach(), value.detach())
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

        ALL_ATTENTION_FUNCTIONS[self.CAPTURE_ATTN_NAME] = capture_wrapper
        prev_impls: list[tuple[Any, str | None]] = []
        seen_cfgs: set[int] = set()
        candidates = [self.model, self.text_model] + [getattr(layer, "self_attn", None) for layer in self.layers]
        for obj in candidates:
            if obj is not None and hasattr(obj, "config"):
                cfg = obj.config
                if id(cfg) not in seen_cfgs:
                    seen_cfgs.add(id(cfg))
                    prev_impls.append((cfg, getattr(cfg, "_attn_implementation", None)))
                    cfg._attn_implementation = self.CAPTURE_ATTN_NAME

        try:
            self.model.eval()
            last_idx = torch.tensor([input_ids.shape[1] - 1], dtype=torch.long, device=input_ids.device)
            try:
                _ = self.model(input_ids=input_ids, use_cache=False, logits_to_keep=last_idx)
            except TypeError:
                _ = self.model(input_ids=input_ids, use_cache=False)
        finally:
            for cfg, prev in reversed(prev_impls):
                if prev is not None:
                    cfg._attn_implementation = prev

        if set(captured.keys()) != self.full_attn_set:
            missing = sorted(self.full_attn_set - set(captured.keys()))
            raise RuntimeError(f"Failed to capture K/V for full-attention layers: {missing}")
        return FrozenFullAttnKV(kv_by_layer=captured, seq_len=int(input_ids.shape[1]))

    def forward_from_kv(
        self,
        frozen_kv: FrozenFullAttnKV,
        prefix_lengths: Sequence[int] | torch.Tensor,
    ) -> torch.Tensor:
        """Query frozen full-attention K/V caches at M checkpoints in parallel; returns [M] logits."""
        device = self.probe_embedding.device
        dtype = self.model.get_input_embeddings().weight.dtype

        if isinstance(prefix_lengths, torch.Tensor):
            pos = prefix_lengths.to(device=device, dtype=torch.long).reshape(-1)
        else:
            pos = torch.tensor([int(p) for p in prefix_lengths], device=device, dtype=torch.long)
        if pos.numel() == 0 or int(pos.min().item()) < 1 or int(pos.max().item()) > frozen_kv.seq_len:
            raise ValueError(f"prefix_lengths must be in [1, {frozen_kv.seq_len}]")

        m = pos.shape[0]
        hidden = self.probe_embedding.to(dtype).view(1, 1, -1).expand(1, m, -1).contiguous()
        pos_ids = pos.unsqueeze(0)  # [1, M]
        pos_emb = self.text_model.rotary_emb(hidden, pos_ids)
        attn_mask = build_probe_attention_mask(frozen_kv.seq_len, pos, dtype)
        private_cache = frozen_kv.make_private_cache(self.full_attn_layers)

        with self._verification_context():
            for l_idx in self.full_attn_layers:
                layer = self.layers[l_idx]
                out = layer(
                    hidden,
                    position_embeddings=pos_emb,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    past_key_values=private_cache,
                )
                hidden = out[0] if isinstance(out, tuple) else out

        if hasattr(self.text_model, "norm") and self.text_model.norm is not None:
            hidden = self.text_model.norm(hidden)
        return self.head(hidden[0].float()).squeeze(-1)  # [M]
