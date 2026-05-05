"""Benchmark loaders.

Each loader returns a ``list[dict]`` with the unified schema::

    {
        "id": str,
        "question": str,           # Chinese item text (target-language item)
        "choices": list[str],      # multiple choice options
        "answer": int,             # 0-indexed gold
        "subject": str | None,     # MMMLU 57-subject label, else None
        "source_benchmark": str,   # one of BENCHMARKS keys
        "english_parallel": dict | None,
            # if benchmark ships English-aligned source items, the same
            # schema (without source_benchmark) for the English item
    }

Schema is enforced by ``_validate``. Saving and loading from JSONL guarantees
the analysis pipeline never sees benchmark-native column quirks.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from datasets import load_dataset

from .config import BENCHMARKS, DATA_DIR, BenchmarkSpec


REQUIRED_KEYS = {"id", "question", "choices", "answer", "source_benchmark"}


def _validate(item: Dict[str, Any]) -> None:
    missing = REQUIRED_KEYS - set(item)
    if missing:
        raise ValueError(f"item missing keys {missing}: {item}")
    if not isinstance(item["choices"], list) or len(item["choices"]) < 2:
        raise ValueError(f"choices must be list with >=2 entries: {item}")
    if not isinstance(item["answer"], int):
        raise ValueError(f"answer must be int index: {item}")
    if not 0 <= item["answer"] < len(item["choices"]):
        raise ValueError(f"answer index out of range: {item}")


# ---------------------------------------------------------------------------
# MMMLU
# ---------------------------------------------------------------------------
def _load_mmmlu_zh(spec: BenchmarkSpec) -> List[Dict[str, Any]]:
    ds = load_dataset(spec.hf_id, spec.config, split=spec.split)
    out = []
    answer_map = {"A": 0, "B": 1, "C": 2, "D": 3}
    for i, row in enumerate(ds):
        out.append({
            "id": f"mmmlu_zh_{i:05d}",
            "question": row["Question"],
            "choices": [row["A"], row["B"], row["C"], row["D"]],
            "answer": answer_map[row["Answer"]],
            "subject": row["Subject"],
            "source_benchmark": "mmmlu_zh",
            "english_parallel": None,
        })
    return out


# ---------------------------------------------------------------------------
# Belebele (with English parallel)
# ---------------------------------------------------------------------------
def _load_belebele_zh(spec: BenchmarkSpec) -> List[Dict[str, Any]]:
    ds_zh = load_dataset(spec.hf_id, spec.config, split=spec.split)
    ds_en = load_dataset(spec.hf_id, spec.en_config, split=spec.en_split)
    if len(ds_zh) != len(ds_en):
        raise ValueError(
            f"Belebele zh ({len(ds_zh)}) and en ({len(ds_en)}) split lengths differ"
        )
    out = []
    for i, (r_zh, r_en) in enumerate(zip(ds_zh, ds_en)):
        if r_zh["question_number"] != r_en["question_number"]:
            raise ValueError(f"Belebele alignment broken at row {i}")
        choices_zh = [r_zh[f"mc_answer{k}"] for k in range(1, 5)]
        choices_en = [r_en[f"mc_answer{k}"] for k in range(1, 5)]
        ans = int(r_zh["correct_answer_num"]) - 1
        out.append({
            "id": f"belebele_zh_{i:05d}",
            "question": f"{r_zh['flores_passage']}\n\n{r_zh['question']}",
            "choices": choices_zh,
            "answer": ans,
            "subject": None,
            "source_benchmark": "belebele_zh",
            "english_parallel": {
                "id": f"belebele_en_{i:05d}",
                "question": f"{r_en['flores_passage']}\n\n{r_en['question']}",
                "choices": choices_en,
                "answer": ans,
            },
        })
    return out


# ---------------------------------------------------------------------------
def _load_include_zh(spec: BenchmarkSpec) -> List[Dict[str, Any]]:
    ds = load_dataset(spec.hf_id, spec.config, split=spec.split)
    out = []
    for i, row in enumerate(ds):
        ans = row["answer"]
        if isinstance(ans, str):
            ans = "ABCD".index(ans.strip().upper())
        else:
            ans = int(ans)
        choices = [row["option_a"], row["option_b"], row["option_c"], row["option_d"]]
        out.append({
            "id": f"include_zh_{i:05d}",
            "question": row["question"],
            "choices": choices,
            "answer": ans,
            "subject": row.get("subject"),
            "domain": row.get("domain"),
            "country": row.get("country"),
            "regional_feature": row.get("regional_feature"),
            "level": row.get("level"),
            "source_benchmark": "include_zh",
            "english_parallel": None,
        })
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
_LOADERS = {
    "mmmlu_zh": _load_mmmlu_zh,
    "belebele_zh": _load_belebele_zh,
    "include_zh": _load_include_zh,
}


def load_benchmark(name: str, *, refresh: bool = False) -> List[Dict[str, Any]]:
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark {name}; available: {list(BENCHMARKS)}")
    cache = DATA_DIR / f"{name}.jsonl"
    if cache.exists() and not refresh:
        with cache.open() as f:
            items = [json.loads(line) for line in f if line.strip()]
        for it in items:
            _validate(it)
        return items
    items = _LOADERS[name](BENCHMARKS[name])
    for it in items:
        _validate(it)
    cache.parent.mkdir(parents=True, exist_ok=True)
    with cache.open("w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return items


def normalize_to_jsonl(name: str, refresh: bool = False) -> Path:
    """Force materialise the benchmark to ``data/<name>.jsonl`` and return path."""
    load_benchmark(name, refresh=refresh)
    return DATA_DIR / f"{name}.jsonl"
