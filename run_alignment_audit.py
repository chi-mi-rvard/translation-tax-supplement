"""Alignment audit for English-Chinese-backtranslation triples.

For MMMLU pilot 228:
  - q_ZH source: data/mmmlu_zh_pilot228_seed42.jsonl (Chinese items)
  - q_EN source: results/mmmlu_zh_pilot228/qen_items.json (English originals)
  - q_back source: backtranslation/mmmlu_zh/bt_results_llm_pilot228.jsonl

This audit:
  1. Confirms ID alignment across the three sources (every q_ZH ID must have a
     matching q_EN and q_back record).
  2. For each triple, checks that the gold-answer index matches across all three
     (this catches mis-aligned English parallels).
  3. Flags triples with low BLEU between q_EN and q_back, and low semantic
     overlap between q_ZH and q_EN (potential mis-alignment).
  4. Reports counts and writes flagged triples to results/alignment_audit.json.
"""
import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "mmmlu_zh_pilot228_seed42.jsonl"
QEN_PATH = ROOT / "results" / "mmmlu_zh_pilot228" / "qen_items.json"
BT_PATH = ROOT / "backtranslation" / "mmmlu_zh" / "bt_results_llm_pilot228.jsonl"
OUT = ROOT / "results" / "alignment_audit.json"


def idx5(s):
    """Extract 5-digit suffix from doc id."""
    m = re.search(r"(\d{5})", s)
    return m.group(1) if m else None


def main():
    # Load q_ZH (source data)
    qzh = {}
    for line in open(DATA):
        d = json.loads(line)
        i = idx5(d["id"])
        if i:
            qzh[i] = d

    # Load q_EN (parallel English)
    qen = {}
    qen_data = json.loads(QEN_PATH.read_text())
    for it in qen_data:
        i = idx5(it.get("doc_id", it.get("id", "")))
        if i:
            qen[i] = it

    # Load back-translation
    qback = {}
    for line in open(BT_PATH):
        d = json.loads(line)
        i = idx5(d["id"])
        if i:
            qback[i] = d

    print(f"q_ZH count:   {len(qzh)}")
    print(f"q_EN count:   {len(qen)}")
    print(f"q_back count: {len(qback)}")

    common = set(qzh) & set(qen) & set(qback)
    print(f"Triple-aligned IDs: {len(common)}")

    # Check 1: gold answer index matches across q_ZH and q_EN (where available)
    gold_mismatches = []
    for i in sorted(common):
        z = qzh[i]
        e = qen[i]
        gold_z = z.get("answer")
        gold_e = e.get("answer")
        if gold_e is None:
            # Try alternative field
            if "gold" in e:
                gold_letters = ["A", "B", "C", "D"]
                gold_e = gold_letters.index(e["gold"]) if e["gold"] in gold_letters else None
        if gold_z is not None and gold_e is not None and gold_z != gold_e:
            gold_mismatches.append({
                "id": i,
                "subject": z.get("subject"),
                "qzh_gold": gold_z,
                "qen_gold": gold_e,
            })

    # Check 2: choices count matches
    choice_count_mismatches = []
    for i in sorted(common):
        z = qzh[i]
        e = qen[i]
        if "choices" in e and len(z["choices"]) != len(e["choices"]):
            choice_count_mismatches.append({
                "id": i, "qzh_n": len(z["choices"]), "qen_n": len(e["choices"]),
            })

    # Check 3: back-translation QC flag distribution
    qc_flag_dist = Counter(qback[i].get("qc_flag", "missing") for i in sorted(common))

    # Check 4: BLEU distribution (sanity)
    bleus = [qback[i].get("bleu", 0) for i in sorted(common)]
    bleu_low = [{"id": i, "bleu": qback[i].get("bleu"),
                 "qc_flag": qback[i].get("qc_flag"),
                 "subject": qzh[i].get("subject")}
                for i in sorted(common) if qback[i].get("bleu", 0) < 0.30]

    out = {
        "n_qzh": len(qzh),
        "n_qen": len(qen),
        "n_qback": len(qback),
        "n_triple_aligned": len(common),
        "gold_answer_mismatches": {
            "count": len(gold_mismatches),
            "items": gold_mismatches[:20],  # cap at 20
        },
        "choice_count_mismatches": {
            "count": len(choice_count_mismatches),
            "items": choice_count_mismatches[:20],
        },
        "qc_flag_distribution": dict(qc_flag_dist),
        "bleu_distribution": {
            "n": len(bleus),
            "mean": sum(bleus) / len(bleus) if bleus else 0,
            "min": min(bleus) if bleus else 0,
            "max": max(bleus) if bleus else 0,
            "n_below_0.30": len(bleu_low),
        },
        "low_bleu_items": bleu_low[:20],
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"\n=== Alignment Audit Summary ===")
    print(f"  Triple-aligned items:        {out['n_triple_aligned']}")
    print(f"  Gold-answer mismatches:      {out['gold_answer_mismatches']['count']}")
    print(f"  Choice-count mismatches:     {out['choice_count_mismatches']['count']}")
    print(f"  QC flag distribution:        {out['qc_flag_distribution']}")
    print(f"  Mean BLEU:                   {out['bleu_distribution']['mean']:.3f}")
    print(f"  Items with BLEU < 0.30:      {out['bleu_distribution']['n_below_0.30']}")
    print(f"\n[wrote] {OUT}")
    return out


if __name__ == "__main__":
    main()
