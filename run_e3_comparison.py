"""E3 INCLUDE non-translation control comparison.

Aggregate per-model accuracy comparison: MMMLU-zh (translated) vs INCLUDE-zh
(native). Reports each model's accuracy on each benchmark with Wilson 95% CIs,
and the bootstrap CI for the unmatched aggregate gap MMMLU - INCLUDE.

The comparison is unmatched: items are not paired on difficulty, topic, or
register, and item-level effects cannot be isolated from content-distribution
effects. Results are interpreted as external-validity evidence rather than
item-level counterfactuals.

Resumable: works with whatever subset of models has finished INCLUDE scoring.
"""
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0, 0.0)
    p = k / n
    denom = 1 + z**2 / n
    c = (p + z**2 / (2*n)) / denom
    h = z * math.sqrt(p*(1-p)/n + z**2/(4*n*n)) / denom
    return p, max(0, c-h), min(1, c+h)


def bootstrap_diff(accs1, accs2, B=10000, seed=42):
    """Vectorized bootstrap of acc1_mean - acc2_mean."""
    if not accs1 or not accs2:
        return 0.0, 0.0, 0.0
    try:
        import numpy as np
        rng = np.random.default_rng(seed)
        a1 = np.asarray(accs1, dtype=np.float64)
        a2 = np.asarray(accs2, dtype=np.float64)
        obs = float(a1.mean() - a2.mean())
        idx1 = rng.integers(0, len(a1), size=(B, len(a1)))
        idx2 = rng.integers(0, len(a2), size=(B, len(a2)))
        m1 = a1[idx1].mean(axis=1)
        m2 = a2[idx2].mean(axis=1)
        diffs = np.sort(m1 - m2)
        return obs, float(diffs[int(0.025 * B)]), float(diffs[int(0.975 * B) - 1])
    except ImportError:
        # Pure-Python fallback (slower)
        rng = random.Random(seed)
        obs = sum(accs1) / len(accs1) - sum(accs2) / len(accs2)
        diffs = []
        n1, n2 = len(accs1), len(accs2)
        for _ in range(B):
            s1 = sum(accs1[rng.randrange(n1)] for _ in range(n1)) / n1
            s2 = sum(accs2[rng.randrange(n2)] for _ in range(n2)) / n2
            diffs.append(s1 - s2)
        diffs.sort()
        return obs, diffs[int(0.025 * B)], diffs[int(0.975 * B) - 1]


def load_accs(path):
    """Load list of {acc, pred} from item_level.json."""
    if not Path(path).exists():
        return []
    rows = json.loads(Path(path).read_text())
    return [r["acc"] for r in rows if r.get("pred") is not None]


def main():
    models = [
        "gpt-4o", "gpt-4o-mini", "gpt-5.4-mini",
        "deepseek-chat", "qwen-max", "glm-4.5",
        "llama-3.3-70b-instruct", "qwen2.5-72b-instruct", "glm-4-air",
    ]

    print("=" * 78)
    print("E3 — INCLUDE (native) vs MMMLU-zh (translated) accuracy comparison")
    print("=" * 78)
    print(f"{'model':<25} {'MMMLU-zh':<22} {'INCLUDE-zh':<22} {'MMMLU − INC':<22}")

    out = []
    for m in models:
        # MMMLU-zh accuracy
        mmmlu_path = RES / "mmmlu_zh_pilot228" / f"{m.replace('-instruct','-70b').replace('qwen2.5-72b-instruct','qwen2.5-72b')}_qZH" / "item_level.json"
        # Try alternate names
        candidates = [
            RES / "mmmlu_zh_pilot228" / f"{m}_qZH" / "item_level.json",
            RES / "mmmlu_zh_pilot228" / f"{m.replace('-instruct','')}_qZH" / "item_level.json",
            RES / "mmmlu_zh_pilot228" / f"llama-3.3-70b_qZH" / "item_level.json" if "llama" in m else None,
            RES / "mmmlu_zh_pilot228" / f"qwen2.5-72b_qZH" / "item_level.json" if "qwen2.5" in m else None,
        ]
        candidates = [c for c in candidates if c is not None]
        mmmlu_path = next((c for c in candidates if c.exists()), None)
        # INCLUDE
        inc_path = RES / "include_zh" / m / "item_level.json"
        inc_agg_path = RES / "include_zh" / m / "aggregate.json"

        mmmlu_accs = load_accs(mmmlu_path) if mmmlu_path else []
        inc_accs = load_accs(inc_path)

        if not mmmlu_accs or not inc_accs:
            print(f"  {m:<25} MMMLU={'OK' if mmmlu_accs else 'MISSING'} INCLUDE={'OK' if inc_accs else 'PENDING'}")
            continue

        m_p, m_lo, m_hi = wilson(sum(mmmlu_accs), len(mmmlu_accs))
        i_p, i_lo, i_hi = wilson(sum(inc_accs), len(inc_accs))
        diff_obs, diff_lo, diff_hi = bootstrap_diff(mmmlu_accs, inc_accs)

        out.append({
            "model": m,
            "mmmlu_n": len(mmmlu_accs),
            "mmmlu_acc": m_p,
            "mmmlu_ci": [m_lo, m_hi],
            "include_n": len(inc_accs),
            "include_acc": i_p,
            "include_ci": [i_lo, i_hi],
            "diff_mmmlu_minus_include": diff_obs,
            "diff_ci_95": [diff_lo, diff_hi],
        })
        print(f"  {m:<25} {m_p:.3f} [{m_lo:.3f},{m_hi:.3f}]  "
              f"{i_p:.3f} [{i_lo:.3f},{i_hi:.3f}]  "
              f"{diff_obs:+.3f} [{diff_lo:+.3f},{diff_hi:+.3f}]")

    out_path = RES / "phase1_e3_include_comparison.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[wrote] {out_path}")
    return out


if __name__ == "__main__":
    main()
