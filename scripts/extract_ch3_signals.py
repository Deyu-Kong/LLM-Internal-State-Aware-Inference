#!/usr/bin/env python3
"""M1 Step 3: Single-pass exact internal-state signal extraction + zero-perturbation audit.

Reads traces.jsonl + checkpoint_labels.jsonl produced by collect_ch3_rollouts.py and extracts:
- Exact normalized attention entropy, relative K/V norms, depth/step drift, and block-level
  history cache max similarity across all full-attention anchor layers;
- Output-side token entropy & position baselines;
- Compact float16 deep-layer hidden states at checkpoint positions (for hidden-state baseline);
- Strict zero-perturbation verification (collector ON vs OFF logits max_abs_diff == 0.0)
  and per-trace latency overhead measurement (rho_T).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from state_inference.manifest import environment, git_state
from state_inference.runtime.devices import select_idle_gpu
from state_inference.signals.collector import ReadOnlySignalCollector
from state_inference.thinking.parsing import default_thinking_tags


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--rollout-dir", required=True, help="Directory containing traces.jsonl and checkpoint_labels.jsonl")
    p.add_argument("--output-dir", default="results/runs/ch3-m1-signals")
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--allow-any-gpu", action="store_true")
    p.add_argument("--min-free-mib", type=int, default=None)
    p.add_argument("--model", required=True)
    p.add_argument("--model-family", choices=("qwen3", "gemma4"), required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max-seq-len", type=int, default=9216)
    p.add_argument("--save-hidden-states", action="store_true")
    p.add_argument("--zero-perturb-samples", type=int, default=3)
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_model_and_tokenizer(model_path: str):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=False)
    model_type = getattr(cfg, "model_type", "")
    kwargs = {
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "trust_remote_code": False,
    }
    if model_type in ("qwen3_5", "gemma4"):
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(model_path, **kwargs)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    model = model.to("cuda:0")
    model.eval()
    return model, tokenizer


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

    import torch

    started = datetime.now(timezone.utc).isoformat()
    rollout_dir = Path(args.rollout_dir)
    traces = load_jsonl(rollout_dir / "traces.jsonl")
    labels = load_jsonl(rollout_dir / "checkpoint_labels.jsonl")
    trace_map = {(t["sample_id"], t["trace_idx"]): t for t in traces}
    if args.limit is not None:
        labels = labels[: args.limit]

    t_load0 = time.perf_counter()
    model, tokenizer = load_model_and_tokenizer(args.model)
    load_seconds = time.perf_counter() - t_load0

    start_tag, _ = default_thinking_tags(args.model_family)
    feature_rows: list[dict] = []
    hidden_chunks: list[torch.Tensor] = []
    hidden_index: list[dict] = []

    zero_perturb_max_diff = 0.0
    zero_perturb_checked = 0
    base_times: list[float] = []
    collect_times: list[float] = []
    skipped_long = 0

    t_all0 = time.perf_counter()
    with ReadOnlySignalCollector(model) as collector:
        full_attn_layers = list(collector.full_attn_layers)
        for idx, lb in enumerate(labels):
            tr = trace_map[(lb["sample_id"], lb["trace_idx"])]
            ckpts = lb["checkpoints"]
            if not ckpts:
                continue

            prompt_ids = tokenizer.encode(tr["prompt_text"], add_special_tokens=False)
            if not tr["prompt_started_thinking"]:
                tag_ids = tokenizer.encode(f"{start_tag}\n", add_special_tokens=False)
                prompt_ids = prompt_ids + tag_ids
            think_ids = tokenizer.encode(tr["thinking_text"], add_special_tokens=False)

            full_ids = prompt_ids + think_ids
            if len(full_ids) > args.max_seq_len:
                skipped_long += 1
                continue

            prompt_len = len(prompt_ids)
            abs_positions = []
            think_positions = []
            valid_ckpts = []
            for c in ckpts:
                tp = int(c["thinking_token_pos"])
                abs_p = prompt_len + tp - 1
                if 0 <= abs_p < len(full_ids):
                    abs_positions.append(abs_p)
                    think_positions.append(tp)
                    valid_ckpts.append(c)
            if not abs_positions:
                continue

            input_tensor = torch.tensor([full_ids], dtype=torch.long, device="cuda:0")

            # Optional zero-perturbation + overhead audit on first N traces (with 1 warmup pass on first trace)
            if zero_perturb_checked < args.zero_perturb_samples:
                if zero_perturb_checked == 0:
                    with torch.no_grad():
                        _ = model(input_ids=input_tensor[:, : min(64, input_tensor.shape[1])], use_cache=False)
                    torch.cuda.synchronize()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.no_grad():
                    pos_idx = torch.tensor(abs_positions, dtype=torch.long, device="cuda:0")
                    try:
                        ref_out = model(input_ids=input_tensor, use_cache=False, logits_to_keep=pos_idx)
                        ref_logits = ref_out.logits[0].float()
                    except TypeError:
                        ref_out = model(input_ids=input_tensor, use_cache=False)
                        ref_logits = ref_out.logits[0, pos_idx, :].float()
                torch.cuda.synchronize()
                base_times.append(time.perf_counter() - t0)

                torch.cuda.synchronize()
                t1 = time.perf_counter()
                bundle, ckpt_logits = collector.collect_for_sequence(
                    input_tensor, abs_positions, think_positions, prompt_len=prompt_len
                )
                torch.cuda.synchronize()
                collect_times.append(time.perf_counter() - t1)

                diff = float((ref_logits - ckpt_logits).abs().max().item())
                zero_perturb_max_diff = max(zero_perturb_max_diff, diff)
                zero_perturb_checked += 1
            else:
                bundle, _ = collector.collect_for_sequence(
                    input_tensor, abs_positions, think_positions, prompt_len=prompt_len
                )

            for c, feat in zip(valid_ckpts, bundle.per_checkpoint_features):
                row = {
                    "sample_id": lb["sample_id"],
                    "root_id": lb["root_id"],
                    "dataset": lb["dataset"],
                    "level": lb["level"],
                    "trace_idx": lb["trace_idx"],
                    "has_end_tag": lb["has_end_tag"],
                    "thinking_tokens_total": lb["thinking_tokens"],
                    "final_answer_correct": bool(lb["final_answer_correct"]),
                    "erroneous_convergence": bool(lb["erroneous_convergence"]),
                    "y_red_self": int(c["y_red_self"]),
                    "y_red_safe": int(c["y_red_safe"]),
                    "y_corr": int(c["y_corr"]),
                    **feat,
                }
                feature_rows.append(row)

            if args.save_hidden_states and bundle.deep_hidden_states is not None:
                hidden_chunks.append(bundle.deep_hidden_states)
                for c in valid_ckpts:
                    hidden_index.append(
                        {
                            "sample_id": lb["sample_id"],
                            "trace_idx": lb["trace_idx"],
                            "thinking_token_pos": int(c["thinking_token_pos"]),
                            "y_red_self": int(c["y_red_self"]),
                            "y_corr": int(c["y_corr"]),
                        }
                    )

            if (idx + 1) % 50 == 0:
                print(f"Extracted {idx + 1}/{len(labels)} traces ({len(feature_rows)} checkpoints)", flush=True)

    extract_seconds = time.perf_counter() - t_all0

    feat_path = run_dir / "checkpoint_features.jsonl"
    feat_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in feature_rows),
        encoding="utf-8",
    )
    if args.save_hidden_states and hidden_chunks:
        torch.save(
            {"hidden_states": torch.cat(hidden_chunks, dim=0), "index": hidden_index},
            run_dir / "checkpoint_hidden_states.pt",
        )

    mean_base = sum(base_times) / len(base_times) if base_times else 0.0
    mean_col = sum(collect_times) / len(collect_times) if collect_times else 0.0
    rho_t = ((mean_col - mean_base) / mean_base) if mean_base > 0 else 0.0

    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "model": args.model,
        "model_family": args.model_family,
        "gpu": gpu_info,
        "full_attn_layers": full_attn_layers,
        "load_seconds": round(load_seconds, 2),
        "extract_seconds": round(extract_seconds, 2),
        "traces_processed": len(labels) - skipped_long,
        "traces_skipped_overlength": skipped_long,
        "checkpoints_extracted": len(feature_rows),
        "zero_perturbation_audit": {
            "checked_traces": zero_perturb_checked,
            "max_abs_logits_diff": zero_perturb_max_diff,
            "passed": zero_perturb_max_diff == 0.0,
            "mean_baseline_forward_s": round(mean_base, 4),
            "mean_collector_forward_s": round(mean_col, 4),
            "relative_latency_overhead_rho_T": round(rho_t, 4),
        },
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
