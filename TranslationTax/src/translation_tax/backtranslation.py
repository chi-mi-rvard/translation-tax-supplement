"""Back-translation pipelines and quality control.

Two implementations:

* ``NLLBBackTranslator`` — local, reproducible, NLLB-200 distilled 1.3B.
* ``LLMBackTranslator`` — commercial LLM ceiling reference via the project's
  API gateway using an OpenAI-compatible chat-completions endpoint.

QC computes corpus-level sacreBLEU plus per-item BLEU and BERTScore F1.
Items below the configured thresholds are flagged ``excluded_qc``. The
flags do not modify the source dataset; downstream analysis decides whether
to drop, weight, or stratify.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from tqdm import tqdm

from .config import (
    BACKTRANS_DIR,
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    NLLB_MODEL_ID,
    NLLB_SRC,
    NLLB_TGT,
    QC_BERT_F1_THRESHOLD,
    QC_BLEU_THRESHOLD,
    GATEWAY_API_KEY,
    GATEWAY_BASE_URL,
)


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------
def join_item_for_translation(item: Dict[str, Any]) -> str:
    """Render a benchmark item as a single string for round-trip translation.

    The structured form is preserved as paired numbered lines so that the
    back-translation can be parsed back into question + choices.
    """
    parts = [f"Q: {item['question']}"]
    for i, c in enumerate(item["choices"]):
        parts.append(f"({chr(65+i)}) {c}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# NLLB
# ---------------------------------------------------------------------------
@dataclass
class NLLBBackTranslator:
    """Local back-translator using NLLB-200 distilled 1.3B."""
    model_id: str = NLLB_MODEL_ID
    src_lang: str = NLLB_SRC
    tgt_lang: str = NLLB_TGT
    device: str = "cpu"   # set to "cuda" if GPU available
    max_input_tokens: int = 512
    max_new_tokens: int = 512
    _tok: Any = None
    _model: Any = None

    def _load(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.model_id, src_lang=self.src_lang)
        self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        if self.device == "cuda":
            try:
                import torch
                self._model = self._model.to("cuda")
            except Exception:
                self.device = "cpu"

    def translate(self, texts: Iterable[str]) -> List[str]:
        self._load()
        import torch
        out: List[str] = []
        forced_bos = self._tok.convert_tokens_to_ids(self.tgt_lang)
        for t in texts:
            enc = self._tok(
                t,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_input_tokens,
            )
            if self.device == "cuda":
                enc = {k: v.to("cuda") for k, v in enc.items()}
            with torch.no_grad():
                gen = self._model.generate(
                    **enc,
                    forced_bos_token_id=forced_bos,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=4,
                    no_repeat_ngram_size=3,
                )
            out.append(self._tok.batch_decode(gen, skip_special_tokens=True)[0])
        return out


# ---------------------------------------------------------------------------
# LLM (API gateway)
# ---------------------------------------------------------------------------
SYSTEM_PROMPT_BT = (
    "You are a professional Chinese-to-English translator. Translate the user's "
    "Chinese text to English faithfully and literally. Preserve the multiple-choice "
    "structure, line breaks, and labels (Q:, (A), (B), (C), (D)). Output only the "
    "English translation, no commentary."
)


@dataclass
class LLMBackTranslator:
    model: str = "deepseek-chat"
    base_url: str = GATEWAY_BASE_URL
    api_key: str = GATEWAY_API_KEY
    timeout: int = DEFAULT_REQUEST_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES

    def translate(self, texts: Iterable[str]) -> List[str]:
        import json as _json
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen
        out: List[str] = []
        for t in texts:
            payload = _json.dumps({
                "model": self.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT_BT},
                    {"role": "user", "content": t},
                ],
                "temperature": 0.0,
                "max_tokens": 1024,
            }).encode()
            last_err: Optional[Exception] = None
            for attempt in range(self.max_retries):
                try:
                    req = Request(
                        f"{self.base_url}/chat/completions",
                        data=payload,
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                    resp = urlopen(req, timeout=self.timeout)
                    body = _json.loads(resp.read())
                    out.append(body["choices"][0]["message"]["content"])
                    last_err = None
                    break
                except (HTTPError, URLError, TimeoutError) as e:
                    last_err = e
                    time.sleep(1 + attempt)
            if last_err is not None:
                # On persistent failure, emit empty string so that QC will
                # flag the item rather than crash the pipeline.
                out.append("")
        return out


# ---------------------------------------------------------------------------
# Quality control
# ---------------------------------------------------------------------------
def _bleu(hyp: str, ref: str) -> float:
    import sacrebleu
    if not hyp.strip() or not ref.strip():
        return 0.0
    return sacrebleu.sentence_bleu(hyp, [ref]).score / 100.0


def _bertscore_batch(hyps: List[str], refs: List[str]) -> List[float]:
    """Per-item BERTScore F1. Lazy import to keep import cost low."""
    if not hyps:
        return []
    from bert_score import score as bs
    P, R, F1 = bs(hyps, refs, lang="en", rescale_with_baseline=False, verbose=False)
    return [float(x) for x in F1.tolist()]


def run_qc(
    *,
    items: List[Dict[str, Any]],
    backtranslations: List[str],
    benchmark_name: str,
    bleu_threshold: float = QC_BLEU_THRESHOLD,
    bertscore_threshold: float = QC_BERT_F1_THRESHOLD,
    skip_bertscore: bool = False,
) -> List[Dict[str, Any]]:
    """Compute QC stats for each (item, back-translation) pair.

    Items must have ``english_parallel`` for BLEU/BERTScore reference. If
    English parallel is missing (e.g. MMMLU) we cannot compute BLEU or
    BERTScore against the source; we log NaN and the QC flag falls back to
    "no_reference". Such benchmarks need separate handling in analysis.
    """
    if len(items) != len(backtranslations):
        raise ValueError("items and backtranslations length mismatch")

    refs = []
    hyps = []
    has_ref = []
    for it, bt in zip(items, backtranslations):
        ep = it.get("english_parallel")
        if ep is not None:
            refs.append(join_item_for_translation(ep))
            hyps.append(bt)
            has_ref.append(True)
        else:
            has_ref.append(False)

    bleu_scores = []
    for r, h in zip(refs, hyps):
        bleu_scores.append(_bleu(h, r))

    if hyps and not skip_bertscore:
        bert_scores = _bertscore_batch(hyps, refs)
    else:
        bert_scores = [float("nan")] * len(hyps)

    out = []
    j = 0
    for it, bt, has in zip(items, backtranslations, has_ref):
        if has:
            bleu = bleu_scores[j]
            bert = bert_scores[j]
            if bt == "":
                flag = "excluded_qc_empty_translation"
            elif bleu < bleu_threshold or (
                not skip_bertscore and bert < bertscore_threshold
            ):
                flag = "excluded_qc"
            else:
                flag = "ok"
            j += 1
        else:
            bleu = float("nan")
            bert = float("nan")
            flag = "no_reference"
        out.append({
            "id": it["id"],
            "benchmark": benchmark_name,
            "original_zh": join_item_for_translation(it),
            "back_translated_en": bt,
            "english_reference": (
                join_item_for_translation(it["english_parallel"])
                if it.get("english_parallel") else None
            ),
            "bleu": bleu,
            "bertscore": bert,
            "qc_flag": flag,
        })
    return out


def save_backtranslation_results(
    qc_records: List[Dict[str, Any]],
    benchmark_name: str,
    *,
    suffix: str = "",
) -> Path:
    BACKTRANS_DIR.mkdir(parents=True, exist_ok=True)
    out_dir = BACKTRANS_DIR / benchmark_name
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"bt_results{('_' + suffix) if suffix else ''}.jsonl"
    out = out_dir / fname
    with out.open("w") as f:
        for r in qc_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out


def stratified_qc_sample(
    qc_records: List[Dict[str, Any]],
    n: int = 100,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Randomly sample items for human semantic-preservation review.

    Stratifies on whether each record passed automatic QC, so the human
    sample includes both pass and fail items in proportion.
    """
    import random
    rng = random.Random(seed)
    by_flag: Dict[str, List[Dict[str, Any]]] = {}
    for r in qc_records:
        by_flag.setdefault(r["qc_flag"], []).append(r)
    out = []
    flags = list(by_flag)
    for flag in flags:
        share = max(1, int(n * len(by_flag[flag]) / len(qc_records)))
        out.extend(rng.sample(by_flag[flag], min(share, len(by_flag[flag]))))
    rng.shuffle(out)
    return out[:n]
