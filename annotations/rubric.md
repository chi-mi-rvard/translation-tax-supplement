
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
