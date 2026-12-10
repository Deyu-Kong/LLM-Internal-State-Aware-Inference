#!/usr/bin/env python3
"""M3-2 (Exp-2): Collect per-round MTP acceptance & zero-extra-forward internal states in vLLM 0.19.0.

Runs `VLLM_ENABLE_V1_MULTIPROCESSING=0` with `async_scheduling=False` and `K_max=5` on
`Qwen3.5-9B + Native MTP`, attaching `DynamicMTPControllerPlugin(mode="collect")` to capture
exact per-round:
  - Target internal states: h_norm, h_step_drift, h_norm_ratio, target_top1_prob, target_margin, target_entropy
  - Speculative history: prev_accepted, prev_accept_rate, ema_accept_rate, consec_zero_accept, consec_full_accept
  - Live MTP draft confidence: draft_top1_pos0..4, draft_ent_pos0..4, draft_cum_pos0..4
  - Ground-truth accepted tokens per round: y_accepted_len in {0..5}, y_acc_pos0..4

Strictly enforces root_id-isolated train / calibration / untouched test splits across 4 domains
(GSM8K, MATH-500, AIME, HumanEval code) so M3-3 training has zero leakage.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any

# MUST be set before importing vllm so EngineCore runs in-process for telemetry hooks!
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

from state_inference.runtime.devices import select_idle_gpu
from state_inference.speculative.vllm_mtp_controller import DynamicMTPControllerPlugin


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--experiment-id", required=True)
    p.add_argument("--model", default="/data1/kdy/LLMs/Qwen3.5-9B")
    p.add_argument("--k-max", type=int, default=5)
    p.add_argument("--max-tokens", type=int, default=384)
    p.add_argument("--n-train", type=int, default=48)
    p.add_argument("--n-cal", type=int, default=20)
    p.add_argument("--n-test-per-domain", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--gpu", type=int, required=True, choices=(2, 3))
    p.add_argument("--gpu-mem-util", type=float, default=0.72)
    p.add_argument("--min-free-mib", type=int, default=35000)
    p.add_argument("--output-dir", default="results/runs/ch3-m3-exp2")
    return p.parse_args()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def format_prompt(tokenizer: Any, rec: dict) -> str:
    is_code = rec.get("task_type") == "code" or rec.get("dataset") == "humaneval"
    if is_code:
        sys_p = "You are an expert Python programmer. Complete the function cleanly and accurately."
        user_p = f"Complete the following Python function:\n\n```python\n{rec['question']}\n```"
    else:
        sys_p = "You are a careful mathematical problem solver. Reason step by step, and present your final answer inside \\boxed{...}."
        user_p = rec["question"]
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": user_p}],
        tokenize=False,
        add_generation_prompt=True,
    )


def build_splits(tokenizer: Any, n_train: int, n_cal: int, n_test_per_domain: int) -> dict[str, list[dict]]:
    """Build strictly root_id-disjoint train / cal / test_4domains prompt lists."""
    train_all = load_jsonl(Path("data/ch3/train.jsonl"))
    cal_all = load_jsonl(Path("data/ch3/calibration.jsonl"))
    # Include untouched HumanEval tasks split strictly by index: 0..23 train, 24..35 cal, 40.. test!
    he_all = load_jsonl(Path("data/ch3/test_humaneval.jsonl"))

    tr_math = train_all[:: max(1, len(train_all) // (n_train - 12))][: (n_train - 12)]
    tr_code = he_all[:12]
    cal_math = cal_all[:: max(1, len(cal_all) // (n_cal - 6))][: (n_cal - 6)]
    cal_code = he_all[12:18]

    def _pack(rows: list[dict], domain_override: str | None = None) -> list[dict]:
        return [
            {
                "sample_id": r["sample_id"],
                "root_id": r["root_id"],
                "domain": domain_override or r.get("dataset", "math"),
                "prompt": format_prompt(tokenizer, r),
            }
            for r in rows
        ]

    test_gsm = [r for r in load_jsonl(Path("data/ch3/test_gsm8k.jsonl")) if r.get("core_eval")]
    test_math = load_jsonl(Path("data/ch3/test_math500.jsonl"))
    test_aime = load_jsonl(Path("data/ch3/test_aime.jsonl"))
    test_he = he_all[24:]  # zero overlap with tr_code (0..11) and cal_code (12..17)!

    splits = {
        "train": _pack(tr_math) + _pack(tr_code, "humaneval"),
        "calibration": _pack(cal_math) + _pack(cal_code, "humaneval"),
        "test_gsm8k": _pack(test_gsm[:: max(1, len(test_gsm) // n_test_per_domain)][:n_test_per_domain], "gsm8k"),
        "test_math500": _pack(test_math[:: max(1, len(test_math) // n_test_per_domain)][:n_test_per_domain], "math500"),
        "test_aime": _pack(test_aime[:: max(1, len(test_aime) // n_test_per_domain)][:n_test_per_domain], "aime"),
        "test_humaneval": _pack(test_he[:: max(1, len(test_he) // n_test_per_domain)][:n_test_per_domain], "humaneval"),
    }

    # Verify ZERO root_id leakage across train, cal, and all test splits!
    tr_roots = {r["root_id"] for r in splits["train"]}
    cal_roots = {r["root_id"] for r in splits["calibration"]}
    te_roots = {r["root_id"] for sp in ("test_gsm8k", "test_math500", "test_aime", "test_humaneval") for r in splits[sp]}
    assert not (tr_roots & cal_roots), "train/cal overlap!"
    assert not ((tr_roots | cal_roots) & te_roots), "train+cal/test overlap!"
    return splits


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
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=False)
    splits = build_splits(tokenizer, args.n_train, args.n_cal, args.n_test_per_domain)

    t0 = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=args.gpu_mem_util,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        speculative_config={"method": "mtp", "num_speculative_tokens": args.k_max},
        trust_remote_code=False,
    )
    load_s = time.perf_counter() - t0

    plugin = DynamicMTPControllerPlugin(mode="collect", k_max=args.k_max, collect_max_rows=50000)
    plugin.attach(llm)

    # Warmup
    _ = llm.generate([splits["train"][0]["prompt"]], SamplingParams(temperature=0.0, max_tokens=24, seed=42), use_tqdm=False)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, seed=42)
    split_summaries: dict[str, Any] = {}

    for split_name, items in splits.items():
        plugin.reset_stats()
        plugin.collected_rows.clear()
        t_sp = time.perf_counter()
        # Run in clean mini-batches; map vLLM req_id order to sample_id / root_id via single-domain chunks
        by_dom: dict[str, list[dict]] = {}
        for it in items:
            by_dom.setdefault(it["domain"], []).append(it)

        all_rows: list[dict] = []
        for dom, d_items in by_dom.items():
            plugin.set_domain_tag(dom)
            for i in range(0, len(d_items), args.batch_size):
                chunk = d_items[i : i + args.batch_size]
                plugin.collected_rows.clear()
                plugin._pending_collect.clear()
                _ = llm.generate([c["prompt"] for c in chunk], sp, use_tqdm=False)
                # Map chunk req_ids deterministically to sample_id/root_id
                seen_reqs = sorted({r["req_id"] for r in plugin.collected_rows}, key=lambda x: int(x) if x.isdigit() else x)
                rmap = {rid: chunk[idx] for idx, rid in enumerate(seen_reqs) if idx < len(chunk)}
                for r in plugin.collected_rows:
                    meta = rmap.get(r["req_id"], chunk[0])
                    r["sample_id"] = meta["sample_id"]
                    r["root_id"] = meta["root_id"]
                    r["split"] = split_name
                    all_rows.append(r)

        elapsed_s = time.perf_counter() - t_sp
        out_jsonl = run_dir / f"rounds_{split_name}.jsonl"
        out_jsonl.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
        st_sum = plugin.stats.summary()
        st_sum["n_prompts"] = len(items)
        st_sum["n_rounds_logged"] = len(all_rows)
        st_sum["wall_seconds"] = round(elapsed_s, 2)
        split_summaries[split_name] = st_sum
        print(
            f"[Collect {split_name:14s}] prompts={len(items):2d} rounds={len(all_rows):5d} "
            f"acc_rate={st_sum['acceptance_rate']:.4f} E[dn]={st_sum['mean_tokens_per_round']:.3f} ({elapsed_s:.1f}s)",
            flush=True,
        )

    plugin.detach()
    summary = {
        "status": "success",
        "experiment_id": args.experiment_id,
        "started_at": started,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu_info,
        "model": args.model,
        "k_max": args.k_max,
        "max_tokens": args.max_tokens,
        "load_seconds": round(load_s, 2),
        "cross_split_root_overlap": 0,
        "splits": split_summaries,
    }
    (run_dir / "result.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE -> {run_dir / 'result.json'}", flush=True)


if __name__ == "__main__":
    main()
