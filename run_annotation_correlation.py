"""Correlate annotation pilot cue scores with item-level TT_back signal.

Tests E2 identification assumption: items with higher human-judged cue identifiability
should also exhibit larger model-level signals of cue exploitation.

Single-annotator pilot.
"""
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parent
ANN = ROOT / "annotations" / "annotation_pilot_30.json"
RES = ROOT / "results" / "mmmlu_zh_pilot228"


def spearman(x, y):
    n = len(x)
    if n < 2:
        return 0.0, 1.0
    rx = {v: i for i, v in enumerate(sorted(set(x)))}
    ry = {v: i for i, v in enumerate(sorted(set(y)))}
    # Use rank-with-ties (mean rank)
    def ranks(v):
        s = sorted(enumerate(v), key=lambda t: t[1])
        out = [0.0] * len(v)
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1][1] == s[i][1]:
                j += 1
            avg = (i + j) / 2 + 1
            for k in range(i, j + 1):
                out[s[k][0]] = avg
            i = j + 1
        return out
    rx_, ry_ = ranks(x), ranks(y)
    mx = sum(rx_) / n
    my = sum(ry_) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(rx_, ry_)) / n
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx_) / n)
    sy = math.sqrt(sum((b - my) ** 2 for b in ry_) / n)
    if sx == 0 or sy == 0:
        return 0.0, 1.0
    rho = cov / (sx * sy)
    # Approximate t-test p-value
    if abs(rho) >= 1.0:
        return rho, 0.0
    t = rho * math.sqrt((n - 2) / (1 - rho ** 2))
    # Two-sided p (normal approx)
    p = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
    return rho, p


def main():
    annotations = json.loads(ANN.read_text())
    print(f"Loaded {len(annotations)} annotations")

    # For each Group A model, compute item-level TT signal: q_EN.acc - q_back.acc per item
    models = ["gpt-4o", "gpt-4o-mini", "gpt-5.4-mini"]

    print("\n=== Spearman correlation: annotation cue_score vs item-level TT signal ===")
    print(f"{'model':<15} {'dim':<22} {'n':>4} {'rho':>8} {'p':>7}")
    import re
    def idx_of(s):
        m = re.search(r"(\d{5})", s)
        return m.group(1) if m else None

    for m in models:
        en_path = RES / f"{m}_qEN" / "item_level.json"
        bk_path = RES / f"{m}_qback" / "item_level.json"
        if not (en_path.exists() and bk_path.exists()):
            continue
        en = {idx_of(r["doc_id"]): r["acc"]
              for r in json.loads(en_path.read_text())
              if r.get("pred") is not None and idx_of(r["doc_id"])}
        bk = {idx_of(r["doc_id"]): r["acc"]
              for r in json.loads(bk_path.read_text())
              if r.get("pred") is not None and idx_of(r["doc_id"])}

        for dim in ["cue_score", "cultural_residue", "syntactic_residue"]:
            xs, ys = [], []
            for ann in annotations:
                k = idx_of(ann["doc_id"])
                if k and k in en and k in bk:
                    tt_signal = en[k] - bk[k]
                    xs.append(ann[dim])
                    ys.append(tt_signal)
            if len(xs) < 5:
                continue
            rho, p = spearman(xs, ys)
            print(f"  {m:<13} {dim:<22} {len(xs):>4} {rho:>+.4f} {p:>6.4f}")


if __name__ == "__main__":
    main()
