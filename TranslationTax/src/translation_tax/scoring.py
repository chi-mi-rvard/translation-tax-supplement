"""Model scoring on benchmark items via the API gateway.

Implements lm-evaluation-harness-style multiple-choice scoring with two
modes:

* ``letter_extraction``: prompt the model to output a single letter A/B/C/D
  and parse the response. This is the mode used in the present artifact
  because log-probability access is not uniform across the providers we
  query.
* ``logprob`` (stub, not used here): would compare per-choice continuation
  log-probabilities, which would require log-probability access via the
  provider interface.

The present artifact uses fixed-prompt answer extraction because
log-probability access was unavailable through the provider interface.
The same prompt template and the same answer parser are applied to every
(model, item) pair, ensuring within-pipeline comparability.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from tqdm import tqdm

from .config import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_REQUEST_TIMEOUT,
    FEWSHOT,
    RESULTS_DIR,
    GATEWAY_API_KEY,
    GATEWAY_BASE_URL,
)


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------
ANSWER_REGEX = re.compile(r"\b([ABCD])\b")


def _format_mc_prompt(item: Dict[str, Any]) -> str:
    """Format a multiple-choice item as a single user prompt.

    The trailing line ``Answer:`` triggers the model to produce a letter.
    The instruction line is bilingual to elicit a letter from both
    English-centric and Chinese-optimised models with high reliability.
    Few-shot exemplars are prepended outside this function.
    """
    lines = [item["question"], ""]
    for i, choice in enumerate(item["choices"]):
        lines.append(f"{chr(65+i)}. {choice}")
    n = len(item["choices"])
    letters = "/".join(chr(65+i) for i in range(n))
    lines.append("")
    lines.append(
        f"Respond with only one letter ({letters}) and nothing else. "
        f"只回答一个字母（{letters}），不要任何其他内容。"
    )
    lines.append("Answer:")
    return "\n".join(lines)


def _format_fewshot(exemplars: List[Dict[str, Any]]) -> str:
    blocks = []
    for ex in exemplars:
        body = _format_mc_prompt(ex)
        gold = chr(65 + ex["answer"])
        blocks.append(f"{body} {gold}")
    return "\n\n".join(blocks)


def _parse_answer(text: str, n_choices: int) -> Optional[int]:
    """Extract a 0-indexed answer from the model's response.

    The gateway returns short completions; we apply, in order:
      1. an exact-match leading letter pattern, optionally followed by . , ) :
      2. a "Answer is X" / "答案是 X" / "正确答案为 X" pattern
      3. the first standalone valid letter token anywhere in the response
    Returns None if no valid letter is found.
    """
    if not text:
        return None
    valid_letters = "ABCD"[:n_choices]
    cls = f"[{valid_letters}]"

    # 1. leading letter (e.g. "B" or "B." or "B)" or "(B)")
    m = re.match(rf"\s*[\(\[【]?\s*({cls})\s*[\)\]】\.\,\:\.]?", text)
    if m:
        return valid_letters.index(m.group(1))

    # 2. explicit "answer is" patterns, EN + ZH
    patterns = [
        rf"answer\s*(?:is|:)\s*[\(\[【]?\s*({cls})",
        rf"correct\s+answer\s*(?:is|:)\s*[\(\[【]?\s*({cls})",
        rf"答案\s*(?:是|为|:|：)\s*[\(\[【]?\s*({cls})",
        rf"正确答案\s*(?:是|为|:|：)\s*[\(\[【]?\s*({cls})",
        rf"选\s*[\(\[【]?\s*({cls})",
    ]
    for p in patterns:
        m = re.search(p, text, flags=re.IGNORECASE)
        if m:
            return valid_letters.index(m.group(1).upper())

    # 3. any standalone valid letter token in the first 80 chars
    m = re.search(rf"(?:^|[^A-Za-z])({cls})(?:[^A-Za-z]|$)", text[:80])
    if m:
        return valid_letters.index(m.group(1))
    return None


# ---------------------------------------------------------------------------
# Eval client
# ---------------------------------------------------------------------------
@dataclass
class EvalClient:
    model: str
    base_url: str = GATEWAY_BASE_URL
    api_key: str = GATEWAY_API_KEY
    timeout: int = DEFAULT_REQUEST_TIMEOUT
    max_retries: int = DEFAULT_MAX_RETRIES
    temperature: float = 0.0
    max_tokens: int = 8

    def query(self, prompt: str) -> str:
        from urllib.error import HTTPError, URLError
        from urllib.request import Request, urlopen
        import random
        payload = json.dumps({
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }).encode()
        last_err = None
        for attempt in range(self.max_retries):
            try:
                req = Request(
                    f"{self.base_url}/chat/completions",
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                        "Accept": "*/*",
                        "User-Agent": "curl/7.81.0",
                    },
                )
                resp = urlopen(req, timeout=self.timeout)
                body = json.loads(resp.read())
                return body["choices"][0]["message"]["content"]
            except HTTPError as e:
                last_err = e
                # 429 = rate limit, 5xx = server transient: long backoff
                # 401/403 = auth: also transient on the gateway (token-bucket race), retry
                if e.code in (429, 500, 502, 503, 504, 401, 403):
                    base = 4.0 if e.code == 429 else 2.0
                    sleep = base * (2 ** attempt) + random.uniform(0, 1.5)
                    time.sleep(min(sleep, 60.0))
                else:
                    time.sleep(1.0 + attempt)
            except (URLError, TimeoutError) as e:
                last_err = e
                time.sleep(1.5 * (2 ** attempt) + random.uniform(0, 1.0))
        raise RuntimeError(f"query failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def score_item(
    client: EvalClient,
    item: Dict[str, Any],
    *,
    fewshot_exemplars: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    prompt = _format_mc_prompt(item)
    if fewshot_exemplars:
        prompt = _format_fewshot(fewshot_exemplars) + "\n\n" + prompt
    try:
        raw = client.query(prompt)
    except Exception as e:
        return {
            "doc_id": item["id"],
            "acc": 0,
            "prompt": prompt,
            "gold": chr(65 + item["answer"]),
            "pred": None,
            "raw": "",
            "error": str(e)[:200],
        }
    pred = _parse_answer(raw, len(item["choices"]))
    return {
        "doc_id": item["id"],
        "acc": int(pred == item["answer"]) if pred is not None else 0,
        "prompt": prompt,
        "gold": chr(65 + item["answer"]),
        "pred": chr(65 + pred) if pred is not None else None,
        "raw": raw,
    }


def score_benchmark(
    *,
    model: str,
    items: List[Dict[str, Any]],
    benchmark_name: str,
    fewshot_pool: Optional[List[Dict[str, Any]]] = None,
    n_fewshot: Optional[int] = None,
    seed: int = 42,
    save: bool = True,
    progress: bool = False,
    suffix: str = "",
) -> Dict[str, Any]:
    """Run a model over a list of items and return aggregate + per-item scores."""
    client = EvalClient(model=model)
    rng = random.Random(seed)
    if n_fewshot is None:
        n_fewshot = FEWSHOT.get(benchmark_name, 0)
    exemplars: List[Dict[str, Any]] = []
    if n_fewshot and fewshot_pool:
        exemplars = rng.sample(fewshot_pool, min(n_fewshot, len(fewshot_pool)))

    iterator = items
    if progress:
        iterator = tqdm(items, desc=f"{model}/{benchmark_name}", leave=False)

    item_records = []
    for it in iterator:
        rec = score_item(client, it, fewshot_exemplars=exemplars)
        item_records.append(rec)

    n = len(item_records)
    correct = sum(r["acc"] for r in item_records)
    valid = sum(1 for r in item_records if r["pred"] is not None)
    aggregate = {
        "model": model,
        "benchmark": benchmark_name,
        "n_items": n,
        "n_correct": correct,
        "n_valid_response": valid,
        "accuracy": correct / n if n else 0.0,
        "valid_response_rate": valid / n if n else 0.0,
        "fewshot_n": n_fewshot,
        "seed": seed,
        "suffix": suffix,
    }

    if save:
        out_dir = RESULTS_DIR / benchmark_name / model.replace("/", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        item_path = out_dir / f"item_level{('_' + suffix) if suffix else ''}.json"
        agg_path = out_dir / f"aggregate{('_' + suffix) if suffix else ''}.json"
        with item_path.open("w") as f:
            json.dump(item_records, f, ensure_ascii=False, indent=2)
        with agg_path.open("w") as f:
            json.dump(aggregate, f, ensure_ascii=False, indent=2)

    return {"aggregate": aggregate, "items": item_records}
