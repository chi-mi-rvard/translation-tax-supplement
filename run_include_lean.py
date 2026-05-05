"""Lean INCLUDE-zh runner.

Direct urllib calls, no EvalClient. Strict 1.0s pacing.
Bounded retry: 3 attempts max per item (not 6+), short timeouts.
Single failed item is recorded as error and we move on, not retry-stormed.
"""
import sys, os, json, time, re, random
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "include_zh.jsonl"
RES = ROOT / "results" / "include_zh"
RES.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("GATEWAY_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set GATEWAY_API_KEY environment variable before running.")
API_URL = os.environ.get("GATEWAY_API_URL", os.environ.get("GATEWAY_API_URL", ""))

LETTERS = ["A", "B", "C", "D"]

MODELS = [
    "gpt-4o", "gpt-4o-mini", "gpt-5.4-mini",
    "deepseek-chat", "qwen-max", "glm-4.5",
    "llama-3.3-70b-instruct", "qwen2.5-72b-instruct", "glm-4-air",
]

# Pacing
PACE = 1.0
MAX_RETRIES = 3  # bounded! don't retry-storm
TIMEOUT = 20


def call(model, prompt, max_tokens=8):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": max_tokens,
    }).encode("utf-8")
    last_err = None
    for attempt in range(MAX_RETRIES):
        try:
            req = Request(API_URL, data=payload, headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            })
            with urlopen(req, timeout=TIMEOUT) as resp:
                body = json.loads(resp.read())
                return body["choices"][0]["message"]["content"], None
        except HTTPError as e:
            last_err = f"HTTP {e.code}"
            if e.code in (429, 502, 503, 504):
                time.sleep(2 ** attempt + random.uniform(0, 0.5))
            elif e.code in (401, 403):
                # Auth flake — short wait and retry once
                time.sleep(2.0)
            else:
                return None, last_err
        except (URLError, TimeoutError) as e:
            last_err = f"net: {str(e)[:60]}"
            time.sleep(2.0)
    return None, last_err


def fmt(item):
    q = item["question"]
    cs = "\n".join(f"{LETTERS[i]}. {c}" for i, c in enumerate(item["choices"][:4]))
    return f"{q}\n\n{cs}\n\nAnswer with only the single letter (A/B/C/D)."


def parse(raw, n=4):
    if not raw:
        return None
    m = re.search(r"\b([A-D])\b", raw.upper())
    if m:
        i = ord(m.group(1)) - ord("A")
        return i if i < n else None
    return None


def score(model, item, max_tokens=8):
    raw, err = call(model, fmt(item), max_tokens=max_tokens)
    if raw is None:
        return {"doc_id": item["id"], "acc": 0, "pred": None, "raw": "",
                "gold": LETTERS[item["answer"]], "error": err}
    pred = parse(raw, len(item["choices"]))
    return {
        "doc_id": item["id"],
        "acc": int(pred == item["answer"]) if pred is not None else 0,
        "pred": LETTERS[pred] if pred is not None else None,
        "gold": LETTERS[item["answer"]],
        "raw": raw,
    }


def run_model(model, items, max_tokens=8):
    out_dir = RES / model
    out_dir.mkdir(parents=True, exist_ok=True)
    jpath = out_dir / "checkpoint.jsonl"
    fpath = out_dir / "item_level.json"
    apath = out_dir / "aggregate.json"

    if fpath.exists() and apath.exists():
        try:
            existing = json.loads(fpath.read_text())
            if len(existing) == len(items):
                print(f"  [{model}] already complete (n={len(existing)}), skip")
                return
        except Exception:
            pass

    done = {}
    if jpath.exists():
        for line in jpath.open():
            try:
                r = json.loads(line)
                done[r["doc_id"]] = r
            except Exception:
                pass

    todo = [it for it in items if it["id"] not in done]
    print(f"\n[{model}] todo={len(todo)} done={len(done)}/{len(items)}")
    if not todo:
        finalize(model, items, done)
        return

    t0 = time.time()
    cor = val = 0
    n_err_consec = 0
    for it in done.values():
        if it.get("pred") is not None:
            val += 1
        if it.get("acc"):
            cor += 1

    with open(jpath, "a") as fout:
        for i, it in enumerate(todo):
            r = score(model, it)
            fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            done[it["id"]] = r
            if r.get("pred") is not None:
                val += 1
                n_err_consec = 0
            else:
                n_err_consec += 1
            if r.get("acc"):
                cor += 1
            tot = len(done)
            if tot % 50 == 0 or (i + 1) == len(todo):
                el = time.time() - t0
                rate = (i + 1) / max(el, 0.01)
                eta = (len(todo) - i - 1) / max(rate, 0.001)
                print(f"  {model}: {tot}/{len(items)} acc={cor/max(val,1):.4f} "
                      f"valid={val/tot:.4f} elapsed={el:.0f}s eta={eta:.0f}s")
            if n_err_consec >= 20:
                print(f"  [{model}] CIRCUIT BREAKER — 20 consecutive errors, halting")
                break
            time.sleep(PACE)

    finalize(model, items, done)


def finalize(model, items, done):
    out_dir = RES / model
    final = [done[it["id"]] for it in items if it["id"] in done]
    n = len(final)
    cor = sum(r.get("acc", 0) for r in final)
    val = sum(1 for r in final if r.get("pred") is not None)
    agg = {
        "model": model, "set": "qZH_native_control", "n": n,
        "n_correct": cor, "n_valid": val,
        "accuracy": cor / max(n, 1),
        "valid_rate": val / max(n, 1),
        "complete": n == len(items),
    }
    (out_dir / "item_level.json").write_text(json.dumps(final, ensure_ascii=False, indent=2))
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print(f"  [{model}] FINAL n={n} acc={agg['accuracy']:.4f} valid={agg['valid_rate']:.4f} complete={agg['complete']}")


if __name__ == "__main__":
    items = [json.loads(l) for l in open(DATA)]
    items = [it for it in items if len(it.get("choices", [])) == 4]
    print(f"Loaded {len(items)} 4-choice INCLUDE items")
    only = sys.argv[1] if len(sys.argv) > 1 else None
    for m in MODELS:
        if only and only != m:
            continue
        run_model(m, items, max_tokens=16 if "5.4" in m else 8)
    print("\n=== ALL DONE ===")
