"""Strict-QC re-analysis of TT_back.

The raw scoring cache (qback_items_raw_scoring_cache.json) contains items that
were scored but later flagged excluded_qc by BLEU < 0.30 in backtranslation/.
This script recomputes TT_back restricting to items where:
  (a) BT record has qc_flag == 'ok' (BLEU >= 0.30)
  (b) Both qEN and qback scoring rows exist with valid pred
"""
import json
from pathlib import Path
from collections import defaultdict
import math
import random
import statistics

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
DATA = ROOT / "data"
BT_DIR = ROOT / "backtranslation"

random.seed(42)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0, center - half), min(1, center + half))


def bootstrap_paired(diffs, B=10000, seed=42):
    if not diffs:
        return (0.0, 0.0, 0.0, 1.0, 0)
    n = len(diffs)
    obs = sum(diffs) / n
    try:
        import numpy as np
        rng = np.random.default_rng(seed)
        d = np.asarray(diffs, dtype=np.float64)
        idx = rng.integers(0, n, size=(B, n))
        means = d[idx].mean(axis=1)
        means_sorted = np.sort(means)
        lo = float(means_sorted[int(0.025 * B)])
        hi = float(means_sorted[int(0.975 * B) - 1])
        if obs > 0:
            p_one = float((means <= 0).mean())
        else:
            p_one = float((means >= 0).mean())
        p_two = min(1.0, 2 * p_one)
        return (obs, lo, hi, p_two, n)
    except ImportError:
        rng = random.Random(seed)
        means = []
        for _ in range(B):
            s = sum(diffs[rng.randrange(n)] for _ in range(n)) / n
            means.append(s)
        means.sort()
        lo = means[int(0.025 * B)]
        hi = means[int(0.975 * B) - 1]
        if obs > 0:
            p_one = sum(1 for m in means if m <= 0) / B
        else:
            p_one = sum(1 for m in means if m >= 0) / B
        p_two = min(1.0, 2 * p_one)
        return (obs, lo, hi, p_two, n)


def exact_sign_test_p(pos, neg):
    n = pos + neg
    if n == 0:
        return 1.0
    k = max(pos, neg)
    p = sum(math.comb(n, i) for i in range(k, n + 1)) / (2 ** n)
    return min(1.0, 2 * p)


def load_qc_ok_idx(bt_path):
    """Return set of source-item indices (as 5-digit suffix string) where BT is qc_flag=='ok'."""
    out = set()
    if not bt_path.exists():
        return out
    for line in bt_path.open():
        d = json.loads(line)
        if d.get("qc_flag") == "ok":
            idx = d["id"].split("_")[-1]
            out.add(idx)
    return out


def idx_from_doc_id(did):
    """Extract 5-digit index from various doc_id formats."""
    for p in did.split("_"):
        if p.isdigit() and len(p) == 5:
            return p
    return None


def load_acc_by_idx(model_dir):
    p = model_dir / "item_level.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text())
    out = {}
    for r in rows:
        idx = idx_from_doc_id(r["doc_id"])
        if idx and r.get("pred") is not None:
            out[idx] = r["acc"]
    return out


def analyze(benchmark, results_dir, bt_path, label):
    print(f"\n{'='*70}\nSTRICT-QC TT_back analysis — {label}\n{'='*70}")
    qc_ok = load_qc_ok_idx(bt_path)
    print(f"  QC-ok items: {len(qc_ok)}")

    en_models = sorted({d.name.replace("_qEN", "")
                        for d in results_dir.iterdir() if d.is_dir() and d.name.endswith("_qEN")})

    table = []
    for m in en_models:
        en_dir = results_dir / f"{m}_qEN"
        bk_dir = results_dir / f"{m}_qback"
        if not (en_dir.exists() and bk_dir.exists()):
            continue
        en_acc = load_acc_by_idx(en_dir)
        bk_acc = load_acc_by_idx(bk_dir)
        # Strict QC: only items in qc_ok AND with valid scores in both
        common_strict = sorted(set(en_acc) & set(bk_acc) & qc_ok)
        if not common_strict:
            continue
        diffs = [en_acc[i] - bk_acc[i] for i in common_strict]
        en_mean = sum(en_acc[i] for i in common_strict) / len(common_strict)
        bk_mean = sum(bk_acc[i] for i in common_strict) / len(common_strict)
        tt, lo, hi, p, n = bootstrap_paired(diffs, B=10000, seed=42)
        # Sign test on discordant pairs
        pos = sum(1 for d in diffs if d > 0)
        neg = sum(1 for d in diffs if d < 0)
        ties = sum(1 for d in diffs if d == 0)
        p_sign = exact_sign_test_p(pos, neg)

        rec = {
            "model": m,
            "n_strict": n,
            "qEN_acc": en_mean,
            "qback_acc": bk_mean,
            "TT_back": tt,
            "ci95_low": lo,
            "ci95_high": hi,
            "bootstrap_zero_crossing_rate": p,
            "discordant_pos": pos,
            "discordant_neg": neg,
            "ties": ties,
            "p_sign_exact": p_sign,
        }
        table.append(rec)
        print(f"  {m:<15} n={n:>3}  qEN={en_mean:.4f}  qback={bk_mean:.4f}  "
              f"TT={tt:+.4f}  CI=[{lo:+.4f},{hi:+.4f}]  "
              f"zerocross={p:.4f}  pos/neg={pos}/{neg} (ties={ties})  p_sign={p_sign:.4f}")
    return table


def main():
    out = {}

    # MMMLU
    mm_table = analyze(
        "mmmlu_zh",
        RES / "mmmlu_zh_pilot228",
        BT_DIR / "mmmlu_zh" / "bt_results_llm_pilot228.jsonl",
        "MMMLU zh pilot 228",
    )
    # Belebele
    bl_table = analyze(
        "belebele_zh",
        RES / "belebele_zh_pilot100",
        BT_DIR / "belebele_zh" / "bt_results_llm_pilot100.jsonl",
        "Belebele zh pilot 100",
    )

    out["mmmlu"] = mm_table
    out["belebele"] = bl_table

    # Cross-cell directional consistency
    print(f"\n{'='*70}\nCROSS-BENCHMARK directional consistency (strict QC)\n{'='*70}")
    cells = [(m["model"], "MMMLU", m["TT_back"]) for m in mm_table] + \
            [(m["model"], "Belebele", m["TT_back"]) for m in bl_table]
    n_pos = sum(1 for _, _, t in cells if t > 0)
    n_neg = sum(1 for _, _, t in cells if t < 0)
    n_zero = sum(1 for _, _, t in cells if t == 0)
    print(f"  Total cells: {len(cells)}")
    print(f"  Positive: {n_pos}")
    print(f"  Zero: {n_zero}")
    print(f"  Negative: {n_neg}")
    p_dir = exact_sign_test_p(n_pos, n_neg)
    print(f"  Sign-test (pos vs neg, ties dropped) two-sided p = {p_dir:.4f}")
    out["directional_summary"] = {
        "n_cells": len(cells),
        "n_positive": n_pos,
        "n_zero": n_zero,
        "n_negative": n_neg,
        "sign_test_p": p_dir,
    }

    Path(RES / "phase1_strict_qc_analysis.json").write_text(
        json.dumps(out, indent=2, default=str)
    )
    print(f"\n[wrote] {RES / 'phase1_strict_qc_analysis.json'}")
    return out


if __name__ == "__main__":
    main()
