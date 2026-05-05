"""Statistical analysis for the three TranslationTax proxy estimators.

All five paper analyses are implemented as pure functions taking item-level
scoring records or annotation tables and returning summary tables. No global
state.

Analysis 1: TT_back across the three translated benchmarks.
Analysis 2: Spearman correlation of cue_score vs accuracy, separately for
            English-centric and Chinese-optimised model subgroups.
Analysis 3: KS test comparing cue_score distributions across benchmarks.
Analysis 4: per-subject heterogeneity in MMMLU.
Analysis 5: paired comparison against INCLUDE Chinese, matched on rough
            difficulty by model accuracy banding.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Analysis 1: back-translation gap
# ---------------------------------------------------------------------------
def tt_back_gap(
    *,
    score_qen: Dict[str, int],     # item_id -> 0/1 for original English item
    score_q_back: Dict[str, int],  # item_id -> 0/1 for back-translated item
) -> Dict[str, float]:
    """Compute TT_back = score(q_EN) - score(q_back_EN) on the shared id set.

    We restrict to items present in both maps and report the paired
    difference plus a paired bootstrap 95% confidence interval.
    """
    ids = sorted(set(score_qen) & set(score_q_back))
    if not ids:
        return {"n": 0, "mean_qen": float("nan"), "mean_qback": float("nan"),
                "gap": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    a = np.array([score_qen[i] for i in ids], dtype=float)
    b = np.array([score_q_back[i] for i in ids], dtype=float)
    diff = a - b

    rng = np.random.default_rng(0)
    boots = []
    for _ in range(2000):
        idx = rng.integers(0, len(diff), size=len(diff))
        boots.append(diff[idx].mean())
    boots = np.sort(boots)
    return {
        "n": int(len(ids)),
        "mean_qen": float(a.mean()),
        "mean_qback": float(b.mean()),
        "gap": float(diff.mean()),
        "ci_low": float(boots[50]),
        "ci_high": float(boots[1949]),
    }


# ---------------------------------------------------------------------------
# Analysis 2: Spearman correlation of cue_score vs accuracy, by subgroup
# ---------------------------------------------------------------------------
def spearman_subgroup(
    *,
    annotations: List[Dict[str, Any]],     # one row per item: {item_id, cue_score, ...}
    item_accuracy: Dict[Tuple[str, str], float],   # (model, item_id) -> 0/1 or accuracy
    model_groups: Dict[str, str],          # model -> "A_en" or "B_zh" or "C_open"
) -> Dict[str, Any]:
    from scipy.stats import spearmanr

    by_group: Dict[str, Dict[str, List[float]]] = {}
    for ann in annotations:
        item = ann["item_id"]
        for (m, iid), acc in item_accuracy.items():
            if iid != item:
                continue
            grp = model_groups.get(m, "unknown")
            d = by_group.setdefault(grp, {"cue": [], "acc": []})
            d["cue"].append(ann["cue_score"])
            d["acc"].append(acc)

    out = {}
    for grp, data in by_group.items():
        if len(data["cue"]) < 8:
            out[grp] = {"n": len(data["cue"]), "rho": float("nan"), "p": float("nan")}
            continue
        rho, p = spearmanr(data["cue"], data["acc"])
        out[grp] = {"n": len(data["cue"]), "rho": float(rho), "p": float(p)}
    return out


# ---------------------------------------------------------------------------
# Analysis 3: KS test on cue_score distribution across benchmarks
# ---------------------------------------------------------------------------
def ks_distribution(
    *,
    annotations_by_benchmark: Dict[str, List[Dict[str, Any]]],
    field: str = "cue_score",
) -> Dict[str, Dict[str, float]]:
    from scipy.stats import ks_2samp
    benches = sorted(annotations_by_benchmark)
    out: Dict[str, Dict[str, float]] = {}
    for i, b1 in enumerate(benches):
        for b2 in benches[i+1:]:
            x = [a[field] for a in annotations_by_benchmark[b1]]
            y = [a[field] for a in annotations_by_benchmark[b2]]
            if not x or not y:
                continue
            stat, p = ks_2samp(x, y)
            out[f"{b1}__vs__{b2}"] = {"D": float(stat), "p": float(p),
                                      "n1": len(x), "n2": len(y)}
    return out


# ---------------------------------------------------------------------------
# Analysis 4: per-subject heterogeneity in MMMLU
# ---------------------------------------------------------------------------
def per_subject_heterogeneity(
    *,
    item_records: List[Dict[str, Any]],
    item_subjects: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    """Aggregate accuracy per MMMLU subject and report dispersion."""
    by_subject: Dict[str, List[int]] = {}
    for rec in item_records:
        subj = item_subjects.get(rec["doc_id"])
        if subj is None:
            continue
        by_subject.setdefault(subj, []).append(rec["acc"])
    out = {}
    for subj, accs in by_subject.items():
        if not accs:
            continue
        a = np.array(accs, dtype=float)
        out[subj] = {
            "n": int(len(a)),
            "accuracy": float(a.mean()),
            "se": float(a.std(ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0,
        }
    if out:
        accs = np.array([v["accuracy"] for v in out.values()])
        # Inter-subject coefficient of variation
        cv = float(accs.std(ddof=1) / accs.mean()) if accs.mean() > 0 else float("nan")
        return {"per_subject": out, "inter_subject_cv": cv,
                "n_subjects": int(len(out))}
    return {"per_subject": out, "inter_subject_cv": float("nan"),
            "n_subjects": 0}


# ---------------------------------------------------------------------------
# Analysis 5: INCLUDE paired comparison
# ---------------------------------------------------------------------------
def include_paired_comparison(
    *,
    translated_records: Dict[str, List[Dict[str, Any]]],   # benchmark_name -> records
    include_records: List[Dict[str, Any]],
    n_bands: int = 5,
) -> Dict[str, Any]:
    """Compare model accuracy on translated benchmarks vs INCLUDE Chinese
    matched on rough difficulty by accuracy banding.

    For each translated benchmark, compute per-item difficulty bands using
    the *same* model's accuracy on INCLUDE as the difficulty proxy. Then
    pair translated and INCLUDE items by band and report mean accuracy gap.

    The pairing is approximate; we report the gap, the band-specific gaps,
    and the number of items in each band.
    """
    inc_acc = np.array([r["acc"] for r in include_records], dtype=float)
    if inc_acc.size == 0:
        return {"error": "no INCLUDE records"}
    band_edges = np.quantile(inc_acc, np.linspace(0, 1, n_bands + 1))
    out = {}
    for bench, recs in translated_records.items():
        accs = np.array([r["acc"] for r in recs], dtype=float)
        if accs.size == 0:
            continue
        band_inc = np.digitize(inc_acc, band_edges[1:-1])
        band_tr = np.digitize(accs, band_edges[1:-1])
        per_band = []
        for b in range(n_bands):
            ai = inc_acc[band_inc == b]
            at = accs[band_tr == b]
            if ai.size == 0 or at.size == 0:
                continue
            per_band.append({
                "band": int(b),
                "include_n": int(ai.size),
                "translated_n": int(at.size),
                "include_acc": float(ai.mean()),
                "translated_acc": float(at.mean()),
                "gap": float(at.mean() - ai.mean()),
            })
        out[bench] = {
            "n_translated": int(accs.size),
            "n_include": int(inc_acc.size),
            "overall_gap": float(accs.mean() - inc_acc.mean()),
            "per_band": per_band,
        }
    return out


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def load_item_records(path: Path) -> List[Dict[str, Any]]:
    with Path(path).open() as f:
        return json.load(f)


def cohens_kappa(rater1: List[int], rater2: List[int]) -> float:
    """Cohen's kappa for matched ordinal ratings."""
    if len(rater1) != len(rater2):
        raise ValueError("rater length mismatch")
    n = len(rater1)
    if n == 0:
        return float("nan")
    cats = sorted(set(rater1) | set(rater2))
    obs = sum(1 for a, b in zip(rater1, rater2) if a == b) / n
    p1 = {c: rater1.count(c) / n for c in cats}
    p2 = {c: rater2.count(c) / n for c in cats}
    exp = sum(p1[c] * p2[c] for c in cats)
    if exp == 1.0:
        return 1.0
    return (obs - exp) / (1 - exp)
