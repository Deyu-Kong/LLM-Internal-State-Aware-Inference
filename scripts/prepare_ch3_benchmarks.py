#!/usr/bin/env python3
"""Prepare frozen Chapter 3 benchmark splits (GSM8K, MATH, AIME 24/25, HumanEval)."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from state_inference.data.ch3_benchmarks import (
    PINNED_SOURCES,
    build_ch3_splits,
    fetch_pinned_source,
    write_jsonl,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default="data/ch3")
    p.add_argument("--cache-dir", default="data/raw/ch3_cache")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gsm8k-train-pool", type=int, default=200)
    p.add_argument("--math-train-per-level", type=int, default=60)
    p.add_argument("--calibration-fraction", type=float, default=0.30)
    p.add_argument("--gsm8k-core-eval-size", type=int, default=200)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    cache_dir = Path(args.cache_dir)

    raw_sources = {}
    source_provenance = {}
    for name in PINNED_SOURCES:
        rows, digest = fetch_pinned_source(name, cache_dir=cache_dir)
        raw_sources[name] = rows
        source_provenance[name] = {
            **PINNED_SOURCES[name],
            "raw_rows": len(rows),
            "sha256": digest,
        }
        print(f"Fetched {name}: {len(rows)} rows (sha256={digest[:12]})")

    splits, audit = build_ch3_splits(
        raw_sources,
        seed=args.seed,
        gsm8k_train_pool=args.gsm8k_train_pool,
        math_train_per_level=args.math_train_per_level,
        calibration_fraction=args.calibration_fraction,
        gsm8k_core_eval_size=args.gsm8k_core_eval_size,
    )

    file_hashes = {}
    for name, records in splits.items():
        fpath = out_dir / f"{name}.jsonl"
        file_hashes[f"{name}.jsonl"] = {
            "count": len(records),
            "sha256": write_jsonl(fpath, records),
        }

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "sources": source_provenance,
        "audit": audit,
        "files": file_hashes,
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False, indent=2))
    print(f"Wrote manifest to {manifest_path}")


if __name__ == "__main__":
    main()
