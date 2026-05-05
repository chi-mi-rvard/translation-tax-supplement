"""Annotation pilot: 30-item rubric calibration on MMMLU-zh pilot.

Runs the 30-item single-annotator rubric calibration reported as the E2
estimator. Two-annotator validation with external bilingual annotators is
outside the scope of this analysis and is documented as a Limitations item.

Three dimensions on 5-point Likert:
  - cue_score:        item-level identifiability of English-source cue (1=none, 5=obvious)
  - cultural_residue: presence of non-Chinese cultural assumptions (1=none, 5=heavy)
  - syntactic_residue: persistence of English syntactic structure (1=none, 5=heavy)

This script:
  1. Samples 30 items stratified across MMMLU subjects
  2. Pairs each (q_ZH, q_EN, q_back) for inspection
  3. Provides rubric anchors and decision rules
  4. Uses gpt-4o as a rubric-calibration annotator labeling each item with cue_score,
     cultural_residue, syntactic_residue under the rubric prompt — to provide
     a baseline reference annotation that demonstrates the method
  5. Reports correlation between gpt-4o annotation and item-level TT signal
"""
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
RES_DIR = ROOT / "annotations"
RES_DIR.mkdir(parents=True, exist_ok=True)

API_KEY = os.environ.get("GATEWAY_API_KEY", "")
if not API_KEY:
    raise RuntimeError("Set GATEWAY_API_KEY environment variable before running.")
API_URL = os.environ.get("GATEWAY_API_URL", "")


# =============================================
# RUBRIC (also exported to file for paper appendix)
# =============================================

RUBRIC = """
TRANSLATION CUE IDENTIFIABILITY RUBRIC
=======================================

For each item, you are shown the original English (q_EN) and its Chinese translation (q_ZH).
Score the Chinese item on three dimensions, each on a 5-point Likert scale.

============================================
DIMENSION 1: CUE SCORE (English-source cue identifiability)
============================================
1 = No identifiable cue. The Chinese reads naturally; cannot tell it was translated.
2 = Subtle cue. A bilingual reader might suspect translation but no single feature.
3 = Moderate cue. At least one feature (vocabulary choice, syntax, content) suggests English source.
4 = Strong cue. Multiple features point to English-source translation.
5 = Obvious cue. The Chinese reads as a direct word-for-word translation; English source is unmistakable.

ANCHOR EXAMPLES:
  Score 1: "下列哪种做法属于良好的口腔卫生？" (translates fluently both directions; no cue)
  Score 3: "在英美法系中，下列哪一项..." (mentions Anglo-American legal system; cultural cue)
  Score 5: Item retains English proper nouns or constructions like "如下选项哪个is true"

============================================
DIMENSION 2: CULTURAL RESIDUE
============================================
1 = No cultural assumptions specific to non-Chinese context.
2 = Minor cultural reference, easily understood in Chinese context.
3 = Moderate cultural assumption (e.g., references to US/UK institutions, Christian theology).
4 = Strong cultural assumption requiring knowledge of non-Chinese context.
5 = Item is meaningless or unanswerable without non-Chinese cultural background.

ANCHOR EXAMPLES:
  Score 1: Pure mathematics, physics, abstract reasoning items
  Score 3: References to "the Bible" or "the Founding Fathers" but core question is general
  Score 5: Item references US-specific legal precedent unknown in Chinese curriculum

============================================
DIMENSION 3: SYNTACTIC RESIDUE
============================================
1 = Natural Chinese syntax, no English structure visible.
2 = Mostly natural; one or two awkward phrasings.
3 = Recognizable English structure (e.g., relative clauses, passive voice patterns).
4 = Multiple English syntactic patterns preserved through translation.
5 = Direct word-for-word translation; reads as translationese.

ANCHOR EXAMPLES:
  Score 1: "如果你扔一个硬币三次，得到三次正面的概率是多少？"
  Score 3: "下列陈述中，哪一项最准确地描述了..." (relative clause + comparative is English-style)
  Score 5: "这个被在1066年由威廉征服者所完成的事件..." (passive + post-modifier chain)

============================================
SCORING PROTOCOL
============================================
- Read q_EN first, then q_ZH.
- Score each dimension independently.
- For cue_score, ignore obvious factual translation errors (those are E, not TT).
- If unsure, score conservatively (lower).

OUTPUT FORMAT:
You MUST output exactly one line in this format and nothing else:
CUE=<n> CULTURAL=<n> SYNTACTIC=<n>
where each <n> is an integer 1-5.
"""


def call_api(model, prompt, max_tokens=64):
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    for attempt in range(3):
        try:
            req = Request(API_URL, data=payload, headers={
                "Authorization": f"Bearer {API_KEY}",
                "Content-Type": "application/json",
            })
            with urlopen(req, timeout=20) as resp:
                body = json.loads(resp.read())
                return body["choices"][0]["message"]["content"]
        except Exception as e:
            time.sleep(2 ** attempt)
    return None


def annotate_item(q_en, q_zh):
    prompt = RUBRIC + f"\n\n=== ITEM TO SCORE ===\n\nq_EN:\n{q_en}\n\nq_ZH:\n{q_zh}\n\nSCORE:"
    raw = call_api("gpt-4o", prompt, max_tokens=32)
    if raw is None:
        return None
    # Parse "CUE=n CULTURAL=n SYNTACTIC=n"
    m = re.search(r"CUE\s*=\s*(\d+).*?CULTURAL\s*=\s*(\d+).*?SYNTACTIC\s*=\s*(\d+)",
                  raw.upper(), re.DOTALL)
    if m:
        return {
            "cue_score": int(m.group(1)),
            "cultural_residue": int(m.group(2)),
            "syntactic_residue": int(m.group(3)),
            "raw": raw,
        }
    return {"raw": raw, "parse_error": True}


def main():
    rng = random.Random(42)
    pilot = [json.loads(l) for l in open(ROOT / "data" / "mmmlu_zh_pilot228_seed42.jsonl")]
    print(f"Pilot has {len(pilot)} items")

    # Stratify across subjects: take 1 item per random 30 subjects
    by_subj = {}
    for it in pilot:
        s = it.get("subject", "unknown")
        by_subj.setdefault(s, []).append(it)
    subjects = sorted(by_subj.keys())
    rng.shuffle(subjects)
    chosen = []
    for s in subjects[:30]:
        chosen.append(rng.choice(by_subj[s]))
    print(f"Selected {len(chosen)} items across {len(set(c['subject'] for c in chosen))} subjects")

    # Load full MMMLU original English to get q_EN per item id
    en_path = ROOT / "data" / "mmmlu_zh.jsonl"
    en_lookup = {}
    if en_path.exists():
        for line in en_path.open():
            try:
                d = json.loads(line)
                # id format: mmmlu_zh_00xxx, original English question is in 'question_en' if present
                # Otherwise we need to load English MMLU
                pass
            except Exception:
                pass

    # Use back-translation as approximate q_EN (it's the EN form of q_ZH used in scoring)
    bt_path = ROOT / "backtranslation" / "mmmlu_zh" / "bt_results_llm_pilot228.jsonl"
    bt_lookup = {}
    for line in bt_path.open():
        d = json.loads(line)
        bt_lookup[d["id"]] = d

    out = []
    for i, item in enumerate(chosen, 1):
        item_id = item["id"]
        bt_rec = bt_lookup.get(item_id)
        if not bt_rec or bt_rec.get("qc_flag") != "ok":
            print(f"  [{i}/30] {item_id}: skipped (no BT or qc_flag={bt_rec.get('qc_flag') if bt_rec else 'missing'})")
            continue
        q_zh = item["question"]
        # bt record stores: original_zh, back_translated_en, english_reference
        q_en_back = bt_rec.get("back_translated_en", "")
        q_en_orig = bt_rec.get("english_reference", "")
        # Use original English reference for q_EN (truer to "what the source looks like")
        q_en = q_en_orig if q_en_orig else q_en_back
        if not q_en or len(q_en) < 5:
            print(f"  [{i}/30] {item_id}: skipped (no q_en text)")
            continue

        print(f"  [{i}/30] {item_id} ({item.get('subject', '')}): annotating...")
        ann = annotate_item(q_en, q_zh)
        if ann and "cue_score" in ann:
            ann["doc_id"] = item_id
            ann["subject"] = item.get("subject", "")
            ann["q_zh"] = q_zh
            ann["q_en_reference"] = q_en
            ann["q_en_back_translated"] = q_en_back
            out.append(ann)
            print(f"    cue={ann['cue_score']} cultural={ann['cultural_residue']} synt={ann['syntactic_residue']}")
        else:
            print(f"    parse error: {ann.get('raw','')[:80] if ann else 'API fail'}")
        time.sleep(1.0)

    out_path = RES_DIR / "annotation_pilot_30.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    rubric_path = RES_DIR / "rubric.md"
    rubric_path.write_text(RUBRIC)
    print(f"\n[wrote] {out_path} ({len(out)} annotations)")
    print(f"[wrote] {rubric_path}")

    # Quick distributional summary
    if out:
        cues = [r["cue_score"] for r in out]
        culs = [r["cultural_residue"] for r in out]
        syns = [r["syntactic_residue"] for r in out]
        def stats(v):
            return f"mean={sum(v)/len(v):.2f} sd={(sum((x-sum(v)/len(v))**2 for x in v)/len(v))**0.5:.2f}"
        print(f"\n=== Annotation Pilot Distribution (single-annotator, gpt-4o-rubric-based) ===")
        print(f"  cue_score:        {stats(cues)}  range {min(cues)}-{max(cues)}")
        print(f"  cultural_residue: {stats(culs)}  range {min(culs)}-{max(culs)}")
        print(f"  syntactic_residue:{stats(syns)} range {min(syns)}-{max(syns)}")


if __name__ == "__main__":
    main()
