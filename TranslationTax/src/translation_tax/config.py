"""Centralised configuration for TranslationTax experiments.

All experiment-level constants live here. Code modules import names from this
file and never hard-code paths, model lists, or seeds. This keeps reproductions
deterministic and makes the failure-mode of "the same code produces different
numbers on different machines" impossible by construction.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


# ---------------------------------------------------------------------------
# Filesystem
# ---------------------------------------------------------------------------
ROOT = Path(os.environ.get("TT_ROOT", Path(__file__).resolve().parents[3]))
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
BACKTRANS_DIR = ROOT / "backtranslation"
ANNOTATION_DIR = ROOT / "annotations"

for d in (DATA_DIR, RESULTS_DIR, BACKTRANS_DIR, ANNOTATION_DIR):
    d.mkdir(exist_ok=True, parents=True)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------
SEEDS: Tuple[int, int, int] = (42, 123, 2026)


# ---------------------------------------------------------------------------
# Benchmarks. Item counts are empirically verified, not declared.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    hf_id: str
    config: str
    split: str
    n_items: int
    has_english_parallel: bool
    en_config: str | None = None
    en_split: str | None = None


BENCHMARKS: Dict[str, BenchmarkSpec] = {
    "mmmlu_zh": BenchmarkSpec(
        name="mmmlu_zh",
        hf_id="openai/MMMLU",
        config="ZH_CN",
        split="test",
        n_items=14042,
        has_english_parallel=False,  # MMMLU does not ship the English source aligned
        en_config=None,
        en_split=None,
    ),
    "belebele_zh": BenchmarkSpec(
        name="belebele_zh",
        hf_id="facebook/belebele",
        config="zho_Hans",
        split="test",
        n_items=900,
        has_english_parallel=True,
        en_config="eng_Latn",
        en_split="test",
    ),
    "include_zh": BenchmarkSpec(
        name="include_zh",
        hf_id="CohereLabs/include-base-44",
        config="Chinese",
        split="test",
        n_items=545,
        has_english_parallel=False,  # natively Chinese — control
        en_config=None,
        en_split=None,
    ),
}


# ---------------------------------------------------------------------------
# Models. Group structure follows paper Section 4.1.
# Availability has been probed on API gateway 2026-05-04. Models marked
# UNAVAILABLE are kept here to document the design intent; the analysis
# script downgrades to the available subset and reports the gap in limitations.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    name: str
    group: str        # "A_en", "B_zh", "C_open"
    provider: str     # "openai", "anthropic", "google", "deepseek", "qwen", ...
    gateway_id: str
    available: bool


MODELS: List[ModelSpec] = [
    # Group A: English-centric frontier
    ModelSpec("gpt-4o", "A_en", "openai", "gpt-4o", True),
    ModelSpec("gpt-4o-mini", "A_en", "openai", "gpt-4o-mini", True),
    ModelSpec("gpt-5.4-mini", "A_en", "openai", "gpt-5.4-mini", True),
    # ↑ Three OpenAI tiers used as A_en surrogate after Anthropic and Google
    #   API access was unavailable on the gateway as of 2026-05-04. The
    #   limitations section discusses the single-vendor risk and the protocol
    #   for re-running on Claude / Gemini once gateway capacity returns.

    # Group B: Chinese-optimised
    ModelSpec("deepseek-chat", "B_zh", "deepseek", "deepseek-chat", True),
    ModelSpec("qwen-max", "B_zh", "qwen", "qwen-max", True),
    ModelSpec("glm-4.5", "B_zh", "zhipu", "glm-4.5", True),

    # Group C: open-source multilingual mid-size
    ModelSpec("llama-3.3-70b", "C_open", "meta", "llama-3.3-70b-instruct", True),
    ModelSpec("qwen2.5-72b", "C_open", "qwen", "qwen2.5-72b-instruct", True),
    ModelSpec("glm-4-air", "C_open", "zhipu", "glm-4-air", True),
    # ↑ qwen2.5-72b and glm-4-air double as Group C representatives because
    #   Mistral and Falcon were not available through the gateway; their open weights are
    #   public and reproducible.
]


def available_models(group: str | None = None) -> List[ModelSpec]:
    out = [m for m in MODELS if m.available]
    if group is not None:
        out = [m for m in out if m.group == group]
    return out


# ---------------------------------------------------------------------------
# Back-translation
# ---------------------------------------------------------------------------
NLLB_MODEL_ID = "facebook/nllb-200-distilled-1.3B"
NLLB_SRC = "zho_Hans"
NLLB_TGT = "eng_Latn"

# Quality-control thresholds from RA spec.
QC_BLEU_THRESHOLD = 0.30   # sacreBLEU is reported on a 0-100 scale; we use 30.
QC_BERT_F1_THRESHOLD = 0.85


# ---------------------------------------------------------------------------
# Annotation
# ---------------------------------------------------------------------------
N_ANNOTATION_ITEMS_PER_BENCHMARK = 200
N_QC_MANUAL_SAMPLE = 100
COHEN_KAPPA_TARGET = 0.70
COHEN_KAPPA_FALLBACK = 0.60


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
GATEWAY_BASE_URL = os.environ.get("GATEWAY_BASE_URL", "")
GATEWAY_API_KEY = os.environ.get("GATEWAY_API_KEY", "")
DEFAULT_REQUEST_TIMEOUT = 60
DEFAULT_MAX_RETRIES = 3


# ---------------------------------------------------------------------------
# Few-shot evaluation protocol (matches original benchmark protocols)
# ---------------------------------------------------------------------------
FEWSHOT: Dict[str, int] = {
    "mmmlu_zh": 5,
    "belebele_zh": 0,
    "include_zh": 5,
}
