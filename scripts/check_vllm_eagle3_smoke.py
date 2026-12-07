#!/usr/bin/env python3
"""Short GPU smoke check for vLLM 0.19 + Qwen3-8B (+ optional EAGLE-3) on node32.

Strictly checks GPU occupancy via select_idle_gpu before importing torch/vllm.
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


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--output-dir", default="results/runs/vllm-smoke")
    p.add_argument("--gpu", type=int, required=True, choices=(0, 1, 2, 3))
    p.add_argument("--allow-any-gpu", action="store_true", help="Allow GPU 2/3 when explicitly authorized by user")
    p.add_argument(
        "--min-free-mib",
        type=int,
        default=None,
        help="If set, allow 0%%-utilization GPU with residual idle memory as long as free MiB >= this threshold",
    )
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3-8B")
    p.add_argument("--speculator", default=None)
    p.add_argument("--num-speculative-tokens", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    p.add_argument("--max-model-len", type=int, default=2048)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)

    # Guard: verify authorized GPU is idle and pin CUDA_VISIBLE_DEVICES (PCI_BUS_ID index for vLLM 0.19 compatibility).
    allowed = (0, 1, 2, 3) if args.allow_any_gpu else (0, 1)
    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=allowed,
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )

    # Keep all runtime caches off the nearly full root partition.
    os.environ.setdefault("VLLM_CACHE_ROOT", "/data1/kdy/.cache/vllm")
    os.environ.setdefault("TRITON_CACHE_DIR", "/data1/kdy/.triton/cache")
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    from vllm import LLM, SamplingParams

    started = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    llm_kwargs: dict = {
        "model": args.model,
        "dtype": "bfloat16",
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": args.max_model_len,
        "enforce_eager": True,
        "trust_remote_code": False,
    }
    if args.speculator:
        llm_kwargs["speculative_config"] = {
            "method": "eagle3",
            "model": args.speculator,
            "num_speculative_tokens": args.num_speculative_tokens,
        }

    llm = LLM(**llm_kwargs)
    t_load = time.perf_counter() - t0

    prompts = [
        "Solve step by step and give the final integer answer: What is 17 * 24 - 18?",
        "Solve step by step and give the final integer answer: A store sells 3 pens for $12. How much do 11 pens cost?",
    ]
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    t_gen0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    t_gen = time.perf_counter() - t_gen0

    records = []
    total_tokens = 0
    for out in outputs:
        text = out.outputs[0].text
        n_tok = len(out.outputs[0].token_ids)
        total_tokens += n_tok
        records.append({"prompt": out.prompt, "num_tokens": n_tok, "text": text})

    result = {
        "status": "success",
        "gpu": gpu_info,
        "model": args.model,
        "speculator": args.speculator,
        "num_speculative_tokens": args.num_speculative_tokens if args.speculator else 0,
        "load_seconds": round(t_load, 3),
        "generate_seconds": round(t_gen, 3),
        "total_output_tokens": total_tokens,
        "tokens_per_second": round(total_tokens / max(t_gen, 1e-6), 2),
        "outputs": records,
    }
    (run_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    print(json.dumps({k: v for k, v in result.items() if k != "outputs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
