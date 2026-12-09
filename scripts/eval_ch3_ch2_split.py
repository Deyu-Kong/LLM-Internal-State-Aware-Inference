#!/usr/bin/env python3
"""Fast single-pass 3-seed evaluator for saved Channel 2 Active KV Probe checkpoints.

Evaluates one split (`calibration`, `test_gsm8k`, `test_math500`, or `test_aime`) in a
single backbone pass across all saved seeds, saving raw logits per seed to JSONL so
Platt calibration and Dual-Gate Exp-3 analysis run cleanly on CPU in seconds.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

import torch

from state_inference.kv_probe.hybrid_active_probe import HybridActiveKVProbe
from state_inference.runtime.devices import select_idle_gpu
from state_inference.thinking.parsing import answers_equivalent, default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), default="qwen3")
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--rollout-dir", required=True)
    p.add_argument("--split-name", required=True)
    p.add_argument("--output-jsonl", required=True)
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16.0)
    p.add_argument("--max-seq-len", type=int, default=9216)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


@torch.no_grad()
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

    probe = HybridActiveKVProbe(model, rank=args.rank, alpha=args.alpha, head_dims=(128, 64))
    probe.eval()
    seed_states = {
        s: torch.load(Path(args.ckpt_dir) / f"seed_{s}_probe.pt", map_location="cpu", weights_only=True)
        for s in args.seeds
    }

    rdir = Path(args.rollout_dir)
    traces = load_jsonl(rdir / "traces.jsonl")
    labels = load_jsonl(rdir / "checkpoint_labels.jsonl")
    tmap = {(t["sample_id"], int(t["trace_idx"])): t for t in traces}
    start_tag, _ = default_thinking_tags(args.model_family)

    out_path = Path(args.output_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows_written = 0

    with out_path.open("w", encoding="utf-8") as fh:
        for i, lb in enumerate(labels, 1):
            ckpts = lb.get("checkpoints") or []
            if not ckpts:
                continue
            tr = tmap[(lb["sample_id"], int(lb["trace_idx"]))]
            prompt_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
            if not tr["prompt_started_thinking"]:
                prompt_ids = prompt_ids + tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
            think_ids = tokenizer.encode(tr["thinking_text"], add_special_tokens=False)
            full_ids = (prompt_ids + think_ids)[: args.max_seq_len]
            prompt_len = len(prompt_ids)

            prefix_lens, valid_ckpts = [], []
            for c in ckpts:
                p_len = prompt_len + int(c["thinking_token_pos"])
                if 1 <= p_len <= len(full_ids):
                    prefix_lens.append(p_len)
                    valid_ckpts.append(c)
            if not prefix_lens:
                continue

            inp = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")
            fkv = probe.capture_full_attn_kv(inp)
            per_seed = {}
            for s, st in seed_states.items():
                probe.load_state_dict_trainable(st)
                per_seed[s] = probe.forward_from_kv(fkv, prefix_lens).cpu().tolist()
            del fkv, inp
            if i % 25 == 0:
                torch.cuda.empty_cache()

            ref = lb.get("reference_answer")
            for idx_c, c in enumerate(valid_ckpts):
                rec = {
                    "sample_id": lb["sample_id"],
                    "root_id": lb["root_id"],
                    "trace_idx": int(lb["trace_idx"]),
                    "thinking_token_pos": int(c["thinking_token_pos"]),
                    "has_end_tag": bool(lb.get("has_end_tag")),
                    "y_ckpt_corr": int(answers_equivalent(c.get("probe_answer"), ref)),
                    "y_corr": int(c["y_corr"]),
                    "y_red_self": int(c["y_red_self"]),
                    "y_red_safe": int(c["y_red_safe"]),
                }
                for s in args.seeds:
                    rec[f"logit_s{s}"] = round(float(per_seed[s][idx_c]), 6)
                fh.write(json.dumps(rec) + "\n")
                rows_written += 1

            if i % 50 == 0 or i == len(labels):
                print(
                    f"[{args.split_name} GPU {args.gpu}] {i}/{len(labels)} traces, {rows_written} ckpts ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    print(f"DONE {args.split_name}: {rows_written} ckpts in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
