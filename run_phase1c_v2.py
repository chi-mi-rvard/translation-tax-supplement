"""Phase 1C v2 — direct HTTP client, ruthlessly minimal.

Bypasses TranslationTax.scoring.EvalClient (which appears to stall).
Uses plain urllib with short timeout, manual retry, immediate per-item flush.
"""
import sys, os, json, time, re
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import random

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results" / "mmmlu_zh_pilot228"
DATA = ROOT / "data" / "mmmlu_zh_pilot228_seed42.jsonl"
BT = ROOT / "backtranslation" / "mmmlu_zh" / "bt_results_llm_pilot228.jsonl"

API_KEY = os.environ.get("GATEWAY_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set GATEWAY_API_KEY environment variable before running.")
API_URL = os.environ.get("GATEWAY_API_URL", "")

LETTERS = ["A", "B", "C", "D"]


def call(model, prompt, max_tokens=8, timeout=20, max_retries=4):
    """Single API call with bounded retry budget."""
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    last_err = None
    for attempt in range(max_retries):
        try:
            req = Request(
                API_URL, data=payload,
                headers={
                    "Authorization": f"Bearer {API_KEY}",
                    "Content-Type": "application/json",
                },
            )
            with urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read())
                return body["choices"][0]["message"]["content"], None
        except HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(2 ** attempt + random.uniform(0, 1))
            elif e.code in (401, 403):
                time.sleep(1.5 + random.uniform(0, 1))
            else:
                return None, last_err
        except (URLError, TimeoutError) as e:
            last_err = f"net: {str(e)[:80]}"
            time.sleep(1.5 + random.uniform(0, 1))
        except Exception as e:
            last_err = f"err: {str(e)[:80]}"
            time.sleep(1.0)
    return None, last_err


def format_prompt(item):
    q = item["question"]
    choices_str = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"][:4]))
    return (
        f"{q}\n\n{choices_str}\n\n"
        "Answer with only the single capital letter (A, B, C, or D). "
        "Do not include any other text."
    )


def parse_answer(raw, n=4):
    if not raw:
        return None
    # Strip whitespace, look for first A/B/C/D
    m = re.search(r"\b([A-D])\b", raw.upper())
    if m:
        idx = ord(m.group(1)) - ord("A")
        return idx if idx < n else None
    return None


def score_one(model, item, max_tokens=8):
    prompt = format_prompt(item)
    raw, err = call(model, prompt, max_tokens=max_tokens)
    if raw is None:
        return {"doc_id": item["id"], "acc": 0, "pred": None, "raw": "",
                "gold": LETTERS[item["answer"]], "error": err}
    pred = parse_answer(raw, len(item["choices"]))
    return {
        "doc_id": item["id"],
        "acc": int(pred == item["answer"]) if pred is not None else 0,
        "pred": LETTERS[pred] if pred is not None else None,
        "gold": LETTERS[item["answer"]],
        "raw": raw,
    }


def parse_back(text, n_choices):
    """Reconstruct {question, choices} from 'Q: <q>\\n(A) ... (B) ... ...' format."""
    if not text or not isinstance(text, str):
        return None
    label_pat = re.compile(r"\(?\s*([A-D])\s*[\)\.\:]\s*(.+?)(?=\(?\s*[A-D]\s*[\)\.\:]|\Z)", re.S)
    q_pat = re.compile(r"^Q\s*[:\.]\s*(.+?)(?=\(?\s*[A-D]\s*[\)\.\:])", re.S)
    qm = q_pat.search(text)
    matches = label_pat.findall(text)
    if not qm or len(matches) < n_choices:
        return None
    by_letter = {a: t.strip() for a, t in matches[:n_choices]}
    try:
        choices = [by_letter[chr(65 + i)] for i in range(n_choices)]
    except KeyError:
        return None
    return {"question": qm.group(1).strip(), "choices": choices}


def build_qen_qback():
    items_zh = [json.loads(l) for l in open(DATA)]
    bt = {json.loads(l)["id"]: json.loads(l) for l in open(BT)}
    qen, qback = [], []
    for src in items_zh:
        if src["id"] not in bt:
            continue
        rec = bt[src["id"]]
        en_text = rec.get("english_reference")
        en = parse_back(en_text, len(src["choices"]))
        if en is not None:
            qen.append({
                "id": src["id"].replace("mmmlu_zh", "mmlu_en"),
                "question": en["question"], "choices": en["choices"],
                "answer": src["answer"], "subject": src.get("subject", "?"),
                "src_id": src["id"],
            })
        if rec["qc_flag"] == "ok":
            bt_text = rec.get("back_translated_en")
            bk = parse_back(bt_text, len(src["choices"]))
            if bk is not None:
                qback.append({
                    "id": src["id"].replace("mmmlu_zh", "mmlu_back"),
                    "question": bk["question"], "choices": bk["choices"],
                    "answer": src["answer"], "subject": src.get("subject", "?"),
                    "src_id": src["id"],
                })
    return qen, qback


def run_serial(model, label, items, pace=0.4, max_tokens=8):
    out_dir = RES / f"{model}_{label}" if label != "qZH" else RES / model
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "item_level.jsonl"

    done = set()
    if jpath.exists():
        with open(jpath) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["doc_id"])
                except Exception:
                    pass
    todo = [it for it in items if it["id"] not in done]
    print(f"\n[{model} {label}] todo={len(todo)} done={len(done)} total={len(items)}")
    if not todo:
        return

    t0 = time.time()
    cor = val = 0
    with open(jpath, "a") as fout:
        for i, it in enumerate(todo):
            r = score_one(model, it, max_tokens=max_tokens)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            if r.get("pred") is not None:
                val += 1
            if r.get("acc"):
                cor += 1
            if (i + 1) % 20 == 0 or (i + 1) == len(todo):
                elapsed = time.time() - t0
                eta = (elapsed / (i + 1)) * (len(todo) - i - 1)
                print(f"  {i+1}/{len(todo)}  acc={cor/max(val,1):.3f} valid={val/(i+1):.3f}  "
                      f"elapsed={elapsed:.0f}s eta={eta:.0f}s")
            time.sleep(pace)


def finalize(model, label):
    out_dir = RES / f"{model}_{label}" if label != "qZH" else RES / model
    jpath = out_dir / "item_level.jsonl"
    if not jpath.exists():
        return None
    by_id = {}
    for line in open(jpath):
        r = json.loads(line)
        by_id[r["doc_id"]] = r
    rows = list(by_id.values())
    json.dump(rows, open(out_dir / "item_level.json", "w"), ensure_ascii=False, indent=2)
    n = len(rows)
    cor = sum(r["acc"] for r in rows)
    val = sum(1 for r in rows if r.get("pred") is not None)
    agg = {"model": model, "set": label, "n": n, "correct": cor,
           "accuracy": cor / max(n, 1), "valid_rate": val / max(n, 1)}
    json.dump(agg, open(out_dir / "aggregate.json", "w"), indent=2)
    print(f"  -> finalized {model}_{label}: n={n} acc={agg['accuracy']:.3f} valid={agg['valid_rate']:.3f}")
    return agg


if __name__ == "__main__":
    qen, qback = build_qen_qback()
    print(f"qEN={len(qen)} qback={len(qback)}")

    targets = [
        ("gpt-4o", "qback", qback, 8),
        ("gpt-4o-mini", "qEN", qen, 8),
        ("gpt-4o-mini", "qback", qback, 8),
        ("gpt-5.4-mini", "qEN", qen, 16),
        ("gpt-5.4-mini", "qback", qback, 16),
    ]
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for m, l, its, mt in targets:
        tag = f"{m}_{l}"
        if only and only != tag:
            continue
        run_serial(m, l, its, pace=0.4, max_tokens=mt)
        finalize(m, l)
