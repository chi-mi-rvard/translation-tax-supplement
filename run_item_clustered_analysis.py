"""Item-clustered bootstrap for Translation Tax (Group A models, strict-QC subset).

Treats each (benchmark, item) as a cluster with up to three model observations
(one per Group-A model). Bootstrap by resampling clusters with replacement,
then averaging within-cluster means.

This analysis supersedes the cross-cell binomial sign test (which assumed cell
independence) by respecting item-level correlation across models.

Output: results/phase1_item_clustered_analysis.json
"""
import json
import re
from pathlib import Path
from collections import defaultdict

import numpy as np

ROOT = Path(__file__).resolve().parent
GROUP_A = ["gpt-4o", "gpt-4o-mini", "gpt-5.4-mini"]


def canon_id(s):
    """Extract canonical 5-digit id from any of the qEN/qback/bt naming conventions."""
    m = re.search(r"(\d{5})", s)
    return m.group(1) if m else s


def load_pairs(model, bench):
    """Return list of (canonical_id, acc_en, acc_back) for strict-QC items."""
    if bench == "mmmlu":
        base = ROOT / "results/mmmlu_zh_pilot228"
        bt_path = ROOT / "backtranslation/mmmlu_zh/bt_results_llm_pilot228.jsonl"
    else:
        base = ROOT / "results/belebele_zh_pilot100"
        for cand in [ROOT / "backtranslation/belebele_zh/llm_pilot100.jsonl",
                     ROOT / "backtranslation/belebele_zh/bt_results_llm_pilot100.jsonl"]:
            if cand.exists():
                bt_path = cand
                break
        else:
            return []

    qen_path = base / f"{model}_qEN" / "item_level.json"
    qback_path = base / f"{model}_qback" / "item_level.json"
    if not qen_path.exists() or not qback_path.exists() or not bt_path.exists():
        return []

    qen = json.loads(qen_path.read_text())
    qback = json.loads(qback_path.read_text())

    qen_map = {canon_id(r["doc_id"]): r["acc"]
               for r in qen if r.get("pred") is not None}
    qback_map = {canon_id(r["doc_id"]): r["acc"]
                 for r in qback if r.get("pred") is not None}

    qc_ok = set()
    for line in bt_path.open():
        d = json.loads(line)
        if d.get("qc_flag") == "ok":
            qc_ok.add(canon_id(d["id"]))

    out = []
    for cid in qc_ok:
        e = qen_map.get(cid)
        b = qback_map.get(cid)
        if e is not None and b is not None:
            out.append((cid, int(e), int(b)))
    return out


def cluster_bootstrap(records, group_by, B=10000, seed=42):
    """records: list of (model, benchmark, item_id, acc_en, acc_back).
    group_by: function (model, benchmark, item_id) -> cluster key.
    Returns (mean, ci_lo, ci_hi, n_clusters).
    """
    clusters = defaultdict(list)
    for m, bench, iid, e, b in records:
        clusters[group_by(m, bench, iid)].append(e - b)
    cluster_means = np.array([np.mean(v) for v in clusters.values()])
    n = len(cluster_means)
    rng = np.random.default_rng(seed)
    # Vectorized cluster bootstrap: build a (B, n) index matrix and average rows.
    # Avoids a Python-level loop over B replicates and is robust to slow NumPy
    # thread initialization on some systems.
    idx = rng.integers(0, n, size=(B, n))
    boot = cluster_means[idx].mean(axis=1)
    boot.sort()
    return (float(cluster_means.mean()),
            float(boot[int(0.025 * B)]),
            float(boot[int(0.975 * B) - 1]),
            n)


def main():
    records = []
    for m in GROUP_A:
        for bench in ("mmmlu", "belebele"):
            for iid, e, b in load_pairs(m, bench):
                records.append((m, bench, iid, e, b))

    print(f"Records (item x model x benchmark): {len(records)}")
    n_models = len(set(r[0] for r in records))
    n_mmmlu = len(set(r[2] for r in records if r[1] == "mmmlu"))
    n_belebele = len(set(r[2] for r in records if r[1] == "belebele"))
    print(f"Group-A models: {n_models}, MMMLU items: {n_mmmlu}, "
          f"Belebele items: {n_belebele}")

    if not records:
        print("No records loaded. Check that scoring outputs are present.")
        return

    # Primary: cluster by (benchmark, item)
    by_item = lambda m, bench, iid: (bench, iid)
    obs, lo, hi, nc = cluster_bootstrap(records, by_item)
    print(f"\nPrimary item-clustered bootstrap:")
    print(f"  TT_back = {obs:+.5f}  CI95 = [{lo:+.5f}, {hi:+.5f}]  "
          f"n_clusters = {nc}")
    print(f"  CI excludes zero: {(lo > 0) or (hi < 0)}")

    # Sensitivity 1: drop gpt-5.4-mini
    rec_no54 = [r for r in records if r[0] != "gpt-5.4-mini"]
    obs2, lo2, hi2, nc2 = cluster_bootstrap(rec_no54, by_item)
    print(f"\nSensitivity (excl. gpt-5.4-mini): TT={obs2:+.5f} "
          f"CI=[{lo2:+.5f}, {hi2:+.5f}]")

    # Sensitivity 2: MMMLU only
    rec_mmmlu = [r for r in records if r[1] == "mmmlu"]
    obs3, lo3, hi3, nc3 = cluster_bootstrap(rec_mmmlu, lambda m, bench, iid: iid)
    print(f"Sensitivity (MMMLU only): TT={obs3:+.5f} "
          f"CI=[{lo3:+.5f}, {hi3:+.5f}] n_items={nc3}")

    out = {
        "design": ("item-clustered bootstrap of TT_back across Group A models, "
                   "strict-QC subset"),
        "models": GROUP_A,
        "n_records": len(records),
        "n_clusters_item_benchmark": nc,
        "n_mmmlu_items": n_mmmlu,
        "n_belebele_items": n_belebele,
        "primary": {
            "B": 10000, "seed": 42,
            "cluster_mean_tt": obs,
            "ci95_lo": lo, "ci95_hi": hi,
            "ci_excludes_zero": (lo > 0) or (hi < 0),
        },
        "sensitivity_no_gpt54mini": {
            "B": 10000, "seed": 42,
            "cluster_mean_tt": obs2,
            "ci95_lo": lo2, "ci95_hi": hi2,
            "n_clusters": nc2,
        },
        "sensitivity_mmmlu_only": {
            "B": 10000, "seed": 42,
            "cluster_mean_tt": obs3,
            "ci95_lo": lo3, "ci95_hi": hi3,
            "n_clusters": nc3,
        },
        "interpretation": (
            "Item-clustered bootstrap respects item-level correlation across "
            "Group-A models in the strict-QC subset. Each cluster is one "
            "(benchmark, item) pair with up to three model observations. "
            "Replaces the cross-cell binomial sign test, which assumed cell "
            "independence."
        ),
    }
    out_path = ROOT / "results/phase1_item_clustered_analysis.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\n[wrote] {out_path}")


if __name__ == "__main__":
    main()
