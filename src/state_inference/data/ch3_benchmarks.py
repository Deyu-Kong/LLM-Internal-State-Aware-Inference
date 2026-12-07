"""Frozen Chapter 3 benchmark suite builder with strict question-level isolation.

Prepares:
- Train / Calibration pools (GSM8K-train + stratified MATH-train L1-L5),
  strictly quarantined from ALL test questions by normalized question_id.
- Frozen Test suites: GSM8K-test, MATH-500, AIME 2024+2025, HumanEval.
- Stratified 20-question preflight slice (GSM8K + MATH-500 L1-L5 + AIME).
"""
from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
from pathlib import Path
import urllib.request
from typing import Any

from state_inference.data.gsm8k import parse_reference as parse_gsm8k_reference
from state_inference.data.splits import question_id
from state_inference.thinking.parsing import extract_boxed


PINNED_SOURCES: dict[str, dict[str, str]] = {
    "gsm8k_train": {
        "repo": "openai/gsm8k",
        "sha": "740312add88f",
        "path": "main/train-00000-of-00001.parquet",
        "format": "parquet",
    },
    "gsm8k_test": {
        "repo": "openai/gsm8k",
        "sha": "740312add88f",
        "path": "main/test-00000-of-00001.parquet",
        "format": "parquet",
    },
    "math500": {
        "repo": "HuggingFaceH4/MATH-500",
        "sha": "6e4ed1a2a79a",
        "path": "test.jsonl",
        "format": "jsonl",
    },
    "math_train": {
        "repo": "DigitalLearningGmbH/MATH-lighteval",
        "sha": "0530c78699ea",
        "path": "data/train-00000-of-00001.parquet",
        "format": "parquet",
    },
    "aime24": {
        "repo": "Maxwell-Jia/AIME_2024",
        "sha": "8d88b2876a82",
        "path": "aime_2024_problems.parquet",
        "format": "parquet",
    },
    "aime25": {
        "repo": "math-ai/aime25",
        "sha": "563bb8404243",
        "path": "test.jsonl",
        "format": "jsonl",
    },
    "humaneval": {
        "repo": "openai/openai_humaneval",
        "sha": "7dce6050a7d6",
        "path": "openai_humaneval/test-00000-of-00001.parquet",
        "format": "parquet",
    },
}


def _stable_rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode("utf-8")).hexdigest()


def _normalize_level(raw_level: Any) -> int | None:
    if raw_level is None:
        return None
    s = str(raw_level).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else None


def fetch_pinned_source(name: str, cache_dir: Path | None = None, timeout: int = 60) -> tuple[list[dict], str]:
    """Download pinned dataset file from HuggingFace (with optional local cache) and parse rows."""
    spec = PINNED_SOURCES[name]
    url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['sha']}/{spec['path']}"
    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        ext = ".parquet" if spec["format"] == "parquet" else ".jsonl"
        cache_path = cache_dir / f"{name}_{spec['sha']}{ext}"

    if cache_path is not None and cache_path.exists():
        raw_bytes = cache_path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            raw_bytes = resp.read()
        if cache_path is not None:
            cache_path.write_bytes(raw_bytes)

    digest = hashlib.sha256(raw_bytes).hexdigest()
    if spec["format"] == "parquet":
        import pyarrow.parquet as pq

        rows = pq.read_table(io.BytesIO(raw_bytes)).to_pylist()
    else:
        rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    return rows, digest


def build_ch3_splits(
    raw_sources: dict[str, list[dict]],
    *,
    seed: int = 42,
    gsm8k_train_pool: int = 200,
    math_train_per_level: int = 60,
    calibration_fraction: float = 0.30,
    gsm8k_core_eval_size: int = 200,
) -> tuple[dict[str, list[dict]], dict[str, Any]]:
    """Construct leakage-free train/calibration/test splits from raw benchmark rows."""
    # 1. Build frozen test suites first so their normalized question_ids form a hard quarantine set.
    test_gsm8k: list[dict] = []
    for idx, row in enumerate(raw_sources["gsm8k_test"]):
        q = row["question"].strip()
        ans, _ = parse_gsm8k_reference(row["answer"])
        qid = question_id(q)
        test_gsm8k.append(
            {
                "sample_id": f"gsm8k:test:{idx:04d}",
                "root_id": f"gsm8k:{qid}",
                "question_hash": qid,
                "dataset": "gsm8k",
                "task_type": "math",
                "split": "test",
                "level": 1,
                "subject": "arithmetic",
                "question": q,
                "reference_answer": ans,
            }
        )
    # Mark deterministic core_eval subset (200 questions) for fast multi-model sweeps
    gsm8k_ranked = sorted(range(len(test_gsm8k)), key=lambda i: _stable_rank(seed, test_gsm8k[i]["sample_id"]))
    core_indices = set(gsm8k_ranked[: min(gsm8k_core_eval_size, len(test_gsm8k))])
    for i, rec in enumerate(test_gsm8k):
        rec["core_eval"] = i in core_indices

    test_math500: list[dict] = []
    for idx, row in enumerate(raw_sources["math500"]):
        q = row["problem"].strip()
        qid = question_id(q)
        test_math500.append(
            {
                "sample_id": f"math500:test:{idx:04d}",
                "root_id": f"math500:{qid}",
                "question_hash": qid,
                "dataset": "math500",
                "task_type": "math",
                "split": "test",
                "level": _normalize_level(row.get("level")),
                "subject": row.get("subject") or "unknown",
                "unique_id": row.get("unique_id"),
                "question": q,
                "reference_answer": str(row["answer"]).strip(),
                "core_eval": True,
            }
        )

    test_aime: list[dict] = []
    for idx, row in enumerate(raw_sources["aime24"]):
        q = row["Problem"].strip()
        qid = question_id(q)
        test_aime.append(
            {
                "sample_id": f"aime24:test:{idx:02d}",
                "root_id": f"aime:{qid}",
                "question_hash": qid,
                "dataset": "aime24",
                "task_type": "math",
                "split": "test",
                "level": 6,
                "subject": "competition_math",
                "source_id": str(row.get("ID", idx)),
                "question": q,
                "reference_answer": str(row["Answer"]).strip(),
                "core_eval": True,
            }
        )
    for idx, row in enumerate(raw_sources["aime25"]):
        q = row["problem"].strip()
        qid = question_id(q)
        test_aime.append(
            {
                "sample_id": f"aime25:test:{idx:02d}",
                "root_id": f"aime:{qid}",
                "question_hash": qid,
                "dataset": "aime25",
                "task_type": "math",
                "split": "test",
                "level": 6,
                "subject": "competition_math",
                "source_id": str(row.get("id", idx)),
                "question": q,
                "reference_answer": str(row["answer"]).strip(),
                "core_eval": True,
            }
        )

    test_humaneval: list[dict] = []
    for idx, row in enumerate(raw_sources["humaneval"]):
        prompt = row["prompt"]
        qid = question_id(prompt)
        test_humaneval.append(
            {
                "sample_id": f"humaneval:test:{idx:03d}",
                "root_id": f"humaneval:{qid}",
                "question_hash": qid,
                "dataset": "humaneval",
                "task_type": "code",
                "split": "test",
                "level": None,
                "subject": "python_code",
                "task_id": row["task_id"],
                "entry_point": row["entry_point"],
                "question": prompt,
                "test_code": row["test"],
                "canonical_solution": row["canonical_solution"],
                "reference_answer": None,
                "core_eval": True,
            }
        )

    quarantined_hashes = {
        rec["question_hash"]
        for suite in (test_gsm8k, test_math500, test_aime, test_humaneval)
        for rec in suite
    }

    # 2. Build leakage-free GSM8K-train pool
    gsm8k_candidates: list[dict] = []
    seen_train_hashes: set[str] = set()
    quarantined_counts = {"gsm8k_train_test_overlap": 0, "math_train_test_overlap": 0, "math_train_no_boxed": 0}
    for idx, row in enumerate(raw_sources["gsm8k_train"]):
        q = row["question"].strip()
        qid = question_id(q)
        if qid in quarantined_hashes:
            quarantined_counts["gsm8k_train_test_overlap"] += 1
            continue
        if qid in seen_train_hashes:
            continue
        seen_train_hashes.add(qid)
        ans, _ = parse_gsm8k_reference(row["answer"])
        gsm8k_candidates.append(
            {
                "sample_id": f"gsm8k:train:{idx:04d}",
                "root_id": f"gsm8k:{qid}",
                "question_hash": qid,
                "dataset": "gsm8k",
                "task_type": "math",
                "level": 1,
                "subject": "arithmetic",
                "question": q,
                "reference_answer": ans,
            }
        )
    gsm8k_candidates.sort(key=lambda r: _stable_rank(seed, r["question_hash"]))
    gsm8k_selected = gsm8k_candidates[: min(gsm8k_train_pool, len(gsm8k_candidates))]

    # 3. Build leakage-free stratified MATH-train pool (Levels 1-5)
    math_by_level: dict[int, list[dict]] = defaultdict(list)
    for idx, row in enumerate(raw_sources["math_train"]):
        q = row["problem"].strip()
        qid = question_id(q)
        if qid in quarantined_hashes:
            quarantined_counts["math_train_test_overlap"] += 1
            continue
        if qid in seen_train_hashes:
            continue
        lvl = _normalize_level(row.get("level"))
        if lvl not in (1, 2, 3, 4, 5):
            continue
        ref = extract_boxed(row.get("solution", ""))
        if not ref:
            quarantined_counts["math_train_no_boxed"] += 1
            continue
        seen_train_hashes.add(qid)
        math_by_level[lvl].append(
            {
                "sample_id": f"math_train:train:{idx:04d}",
                "root_id": f"math:{qid}",
                "question_hash": qid,
                "dataset": "math_train",
                "task_type": "math",
                "level": lvl,
                "subject": row.get("type") or "unknown",
                "question": q,
                "reference_answer": ref,
            }
        )

    math_selected: list[dict] = []
    for lvl in (1, 2, 3, 4, 5):
        bucket = math_by_level[lvl]
        bucket.sort(key=lambda r: _stable_rank(seed, r["question_hash"]))
        math_selected.extend(bucket[: min(math_train_per_level, len(bucket))])

    # 4. Split selected train pools into train vs calibration (stratified by dataset & level)
    train_records: list[dict] = []
    cal_records: list[dict] = []

    def _split_bucket(items: list[dict]) -> None:
        ordered = sorted(items, key=lambda r: _stable_rank(seed + 101, r["question_hash"]))
        n_cal = int(round(len(ordered) * calibration_fraction))
        for i, rec in enumerate(ordered):
            copy = dict(rec)
            if i < n_cal:
                copy["split"] = "calibration"
                cal_records.append(copy)
            else:
                copy["split"] = "train"
                train_records.append(copy)

    _split_bucket(gsm8k_selected)
    for lvl in (1, 2, 3, 4, 5):
        _split_bucket([r for r in math_selected if r["level"] == lvl])

    # 5. Strict cross-split leakage check
    train_hashes = {r["question_hash"] for r in train_records}
    cal_hashes = {r["question_hash"] for r in cal_records}
    if train_hashes & cal_hashes:
        raise RuntimeError("Leakage between train and calibration splits!")
    if (train_hashes | cal_hashes) & quarantined_hashes:
        raise RuntimeError("Leakage between train/calibration and test suites!")

    # 6. Build deterministic 20-question preflight slice (6 GSM8K + 10 MATH-500 L1-L5 + 4 AIME)
    preflight: list[dict] = []
    core_gsm8k = [r for r in test_gsm8k if r["core_eval"]]
    preflight.extend(core_gsm8k[:6])
    for lvl in (1, 2, 3, 4, 5):
        lvl_items = [r for r in test_math500 if r["level"] == lvl]
        preflight.extend(lvl_items[:2])
    preflight.extend(test_aime[:2])
    preflight.extend([r for r in test_aime if r["dataset"] == "aime25"][:2])

    splits = {
        "train": train_records,
        "calibration": cal_records,
        "test_gsm8k": test_gsm8k,
        "test_math500": test_math500,
        "test_aime": test_aime,
        "test_humaneval": test_humaneval,
        "preflight_20": preflight,
    }
    audit = {
        "seed": seed,
        "calibration_fraction": calibration_fraction,
        "cross_split_overlap": 0,
        "quarantined_counts": quarantined_counts,
        "counts": {k: len(v) for k, v in splits.items()},
        "train_by_dataset": {
            "gsm8k": sum(1 for r in train_records if r["dataset"] == "gsm8k"),
            "math_train": sum(1 for r in train_records if r["dataset"] == "math_train"),
        },
        "calibration_by_dataset": {
            "gsm8k": sum(1 for r in cal_records if r["dataset"] == "gsm8k"),
            "math_train": sum(1 for r in cal_records if r["dataset"] == "math_train"),
        },
        "test_gsm8k_core_eval": sum(1 for r in test_gsm8k if r["core_eval"]),
    }
    return splits, audit


def write_jsonl(path: Path, records: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
