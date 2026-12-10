#!/usr/bin/env python3
"""M2.5 Batch 4B (CH3-P1-08): Cross-Chapter Qwen3.5-9B + MTP Compatibility Check in vLLM 0.19.

Verifies whether our Chapter 3 primary model (`Qwen3.5-9B`, which natively includes
`mtp_num_hidden_layers=1` in `config.json`) supports native MTP speculative decoding in vLLM 0.19,
enabling unified model/engine deployment across Chapter 3 (Internal-State Early Stopping) and
Chapter 4 (Confidence-Guided Speculative Decoding).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

from state_inference.runtime.devices import select_idle_gpu


PROMPTS = [
    "Solve step by step and put your final answer in \\boxed{}: A store sells apples for $2 each and oranges for $3 each. If Mia buys 7 apples and 5 oranges and pays with a $50 bill, how much change does she receive?",
    "Solve step by step and put your final answer in \\boxed{}: Find the sum of all integers from 1 to 40 inclusive.",
    "Solve step by step and put your final answer in \\boxed{}: A train travels 180 km in 2.5 hours. At the same average speed, how many kilometers will it travel in 4 hours?",
    "Solve step by step and put your final answer in \\boxed{}: If 3x + 7 = 28, what is the value of 5x - 4?",
    "Solve step by step and put your final answer in \\boxed{}: A rectangle has length 14 cm and perimeter 44 cm. What is its area in square centimeters?",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--gpu", type=int, default=2, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--num-spec-tokens", type=int, default=2)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--output-dir", default="results/runs/ch3-m25-audit")
    return p.parse_args()


def run_vllm_once(
    model_path: str,
    prompts: list[str],
    *,
    gpu_mem_util: float,
    max_tokens: int,
    speculative_config: dict | None,
    enforce_eager: bool = False,
) -> dict:
    import gc
    import torch
    from vllm import LLM, SamplingParams

    kwargs = {
        "model": model_path,
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "gpu_memory_utilization": gpu_mem_util,
        "enforce_eager": enforce_eager,
        "trust_remote_code": False,
    }
    if speculative_config is not None:
        kwargs["speculative_config"] = dict(speculative_config)

    t0 = time.perf_counter()
    llm = LLM(**kwargs)
    load_s = time.perf_counter() - t0

    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=42)
    # Warmup 1 short prompt
    _ = llm.generate([prompts[0]], SamplingParams(temperature=0.0, max_tokens=32, seed=42))

    t1 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    gen_s = time.perf_counter() - t1

    texts = [o.outputs[0].text for o in outs]
    n_toks = [len(o.outputs[0].token_ids) for o in outs]
    tot_toks = sum(n_toks)

    del llm
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "status": "success",
        "load_seconds": round(load_s, 2),
        "gen_seconds": round(gen_s, 3),
        "total_output_tokens": tot_toks,
        "per_prompt_tokens": n_toks,
        "throughput_tok_per_s": round(tot_toks / max(1e-6, gen_s), 2),
        "outputs": texts,
    }


def main() -> None:
    args = parse_args()
    run_dir = Path(args.output_dir) / args.experiment_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()

    gpu_info = select_idle_gpu(
        args.gpu,
        allowed_indices=(2, 3),
        allow_zero_util_with_min_free_mib=args.min_free_mib,
        use_uuid=False,
    )
    os.environ.setdefault("HF_HOME", "/data1/kdy/.cache/huggingface")
    os.environ.setdefault("TMPDIR", "/data1/kdy/tmp")

    from transformers import AutoTokenizer
    import vllm

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    formatted = [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in PROMPTS
    ]

    cfg = json.loads((Path(args.model) / "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    mtp_meta = {k: v for k, v in tc.items() if "mtp" in k.lower() or "nextn" in k.lower()}

    print("[MTP Check] 1/2 Running Qwen3.5-9B vanilla baseline (eager + compiled)...", flush=True)
    base = run_vllm_once(
        args.model,
        formatted,
        gpu_mem_util=args.gpu_mem_util,
        max_tokens=args.max_tokens,
        speculative_config=None,
        enforce_eager=False,
    )
    base_eager = run_vllm_once(
        args.model,
        formatted,
        gpu_mem_util=args.gpu_mem_util,
        max_tokens=args.max_tokens,
        speculative_config=None,
        enforce_eager=True,
    )

    mtp_attempts = []
    mtp_ok = None
    for method, eager in (("mtp", True), ("qwen3_next_mtp", True), ("mtp", False)):
        spec_cfg = {"method": method, "num_speculative_tokens": args.num_spec_tokens}
        print(f"[MTP Check] Trying speculative_config={spec_cfg} enforce_eager={eager}...", flush=True)
        try:
            res = run_vllm_once(
                args.model,
                formatted,
                gpu_mem_util=args.gpu_mem_util,
                max_tokens=args.max_tokens,
                speculative_config=dict(spec_cfg),
                enforce_eager=eager,
            )
            ref_base = base_eager if eager else base
            exact_matches = sum(int(a == b) for a, b in zip(ref_base["outputs"], res["outputs"]))
            res["speculative_config"] = dict(spec_cfg)
            res["enforce_eager"] = eager
            res["exact_text_matches_vs_same_mode_base"] = f"{exact_matches}/{len(formatted)}"
            res["speedup_vs_same_mode_base_x"] = round(
                res["throughput_tok_per_s"] / max(1e-6, ref_base["throughput_tok_per_s"]), 3
            )
            res["speedup_vs_compiled_base_x"] = round(
                res["throughput_tok_per_s"] / max(1e-6, base["throughput_tok_per_s"]), 3
            )
            mtp_attempts.append(res)
            mtp_ok = res
            break
        except Exception as exc:
            mtp_attempts.append(
                {
                    "speculative_config": dict(spec_cfg),
                    "enforce_eager": eager,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {str(exc)[:400]}",
                }
            )

    # Strip full texts from summary to keep JSON compact
    base_summary = {k: v for k, v in base.items() if k != "outputs"}
    base_eager_summary = {k: v for k, v in base_eager.items() if k != "outputs"}
    attempts_summary = [{k: v for k, v in a.items() if k != "outputs"} for a in mtp_attempts]

    out = {
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "gpu": gpu_info,
        "model": args.model,
        "model_mtp_config": mtp_meta,
        "mtp_supported_in_vllm": mtp_ok is not None,
        "baseline_compiled": base_summary,
        "baseline_eager": base_eager_summary,
        "mtp_attempts": attempts_summary,
    }
    (run_dir / "result.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
