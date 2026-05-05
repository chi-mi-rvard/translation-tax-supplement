"""TranslationTax: quantifying English cue inheritance in multilingual benchmarks."""
from . import config
from .loaders import load_benchmark, normalize_to_jsonl
from .backtranslation import (
    NLLBBackTranslator,
    LLMBackTranslator,
    run_qc,
    save_backtranslation_results,
    stratified_qc_sample,
)
from .scoring import EvalClient, score_item, score_benchmark
from .analysis import (
    tt_back_gap,
    spearman_subgroup,
    ks_distribution,
    per_subject_heterogeneity,
    include_paired_comparison,
    cohens_kappa,
)

__version__ = "0.1.0"
