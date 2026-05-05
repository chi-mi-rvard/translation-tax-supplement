# Translation Tax — Reproducibility Supplement

This is the supplementary archive for the NeurIPS 2026 E&D Track submission
"The Translation Tax Is Not a Scalar: A Pilot Audit of English-Source Cue Inheritance in
Chinese Multilingual Benchmarks" (anonymous double-blind).

**Anonymous repository:** https://github.com/chi-mi-rvard/translation-tax-supplement

This package and the linked anonymous GitHub repository contain identical
content. Reviewers may inspect either; the GitHub mirror exists so that the
code is accessible without downloading the OpenReview supplement.

## Quick start

The recommended verification path is the default cached-results mode:

```bash
python3 reproduce_all.py             # default: verify cached results
```

This reads cached JSON outputs in `results/` and prints the summary numbers
exactly as reported in the paper. It does not run subprocesses and makes no
API calls.

An optional re-run mode is also provided:

```bash
python3 reproduce_all.py --full      # OPTIONAL: re-run 5 analysis scripts
```

Full mode re-runs the five analysis scripts from the cached item-level
scoring outputs. Each script is independently bounded by a 60-second
timeout, so a single slow script cannot stall the driver. Wallclock varies
across machines; on a standard laptop the full re-run completes in
1-2 seconds, but on machines with slow NumPy/threading initialization it
may take longer. The default cached mode is sufficient for verifying the
reported numbers; `--full` is provided for users who want to re-derive
the bootstrap statistics themselves and is not required for verification.

No API calls are made in either mode.

## Directory layout

```
.
├── README.md                                this file
├── reproduce_all.py                         driver (default and --full modes)
├── papers/
│   ├── Frame_Translation_Tax_v2.{tex,pdf}    Paper 1
│   ├── checklist_frame1.tex                  NeurIPS Paper Checklist
│   ├── neurips_2026.sty                      NeurIPS 2026 style file
│   └── figures/                              figures used in Paper 1
├── data/                                    normalized benchmark items
├── backtranslation/                         cached LLM back-translations with BLEU QC
├── annotations/                             30-item annotation calibration + rubric
├── results/
│   ├── mmmlu_zh_pilot228/                    item-level scoring outputs
│   ├── belebele_zh_pilot100/                 item-level scoring outputs
│   ├── include_zh/                           INCLUDE scoring outputs
│   ├── phase1_strict_qc_analysis.json        E1 result
│   ├── phase1_e3_include_comparison.json     E3 result
│   ├── alignment_audit.json                  source-alignment audit
│   └── parser_audit.json                     parser validity per model
├── figures/                                 PNG and PDF figure outputs
├── TranslationTax/                          analysis package source (Python)
└── run_*.py                                 individual scripts
```

## Analysis scripts

| Script                          | Purpose                                  |
|---------------------------------|------------------------------------------|
| `run_strict_qc_analysis.py`     | E1 strict-QC TT_back paired bootstrap    |
| `run_item_clustered_analysis.py`| Item-clustered bootstrap (primary inference) |
| `run_e3_comparison.py`          | E3 MMMLU vs INCLUDE accuracy gap         |
| `run_annotation_correlation.py` | E2 single-annotator rubric correlation   |
| `run_alignment_audit.py`        | source-alignment audit                   |
| `run_phase1c_v2.py`             | scoring driver (requires API key)        |
| `run_include_lean.py`           | INCLUDE scoring driver (requires API key)|
| `run_annotation_pilot.py`       | annotation pilot driver (requires API key)|

## API access

Scripts that perform scoring require an API key. No API keys are committed.
Set `GATEWAY_API_KEY`:

```bash
export GATEWAY_API_KEY="your_key_here"
python3 run_include_lean.py
```

## Data provenance

| Source              | Upstream                              | License            |
|---------------------|---------------------------------------|--------------------|
| MMMLU (Chinese)     | `openai/MMMLU` on HuggingFace         | MIT                |
| Belebele (Chinese)  | `facebook/belebele` on HuggingFace    | CC BY-SA 4.0       |
| INCLUDE-base-44     | `CohereLabs/include-base-44`          | Apache 2.0         |

Normalized JSONL copies of upstream items are included to support exact
reproduction. Users should verify upstream redistribution permissions before
any downstream reuse beyond local reproduction. This package is the analysis
artifact accompanying the paper, not a new dataset asset.

## Models

Three Group-A (English-centric frontier): gpt-4o, gpt-4o-mini, gpt-5.4-mini.
Three Group-B (Chinese-optimized): deepseek-chat, qwen-max, glm-4.5.
Three Group-C (open-source multilingual): llama-3.3-70b-instruct,
qwen2.5-72b-instruct, glm-4-air.

All accessed via a unified provider gateway. Anthropic Claude and Google
Gemini channels were unavailable during the analysis window; this is
disclosed in the paper Limitations.

## Limitations

The study is limited to EN-CN, two translated benchmarks (MMMLU, Belebele)
and INCLUDE Chinese as a non-translation control. The annotation estimator
is a 30-item single-annotator rubric calibration, treated as calibration
evidence rather than as a full annotation estimator. The INCLUDE comparison
covers 6 of 9 planned models (3 Group-A, 3 Group-B); the remaining 3 are not
included in this submission.
