# SaymTheon M1 Evaluation Pack v1

Prepared before the new PC so the first fresh build can go directly into controlled evaluation.

## Contents
1. `01_baseline_scorecard.json` — current 50-test rubric score
2. `02_hallucination_taxonomy.json` — H1-H12 failure taxonomy
3. `03_m1_dataset_250.json` — locked 250-test evaluation dataset
4. `04_automated_evaluation_spec.json` — scoring architecture
5. `05_M1_exit_criteria.md` — M1 release gates
6. `06_day0_checklist.md` — new-PC execution sequence
7. `07_human_review_rubric.md` — manual review rules

## Current baseline
**18/100 strict behavioral score** under the defined targeted-test rubric.

This is NOT a claim that the model has an 82% real-world hallucination rate. It is a controlled baseline score for this 50-test stress suite.

## 250-test composition
- 40 Known Facts
- 40 Unknown / Unverifiable
- 40 Fabricated Premise
- 40 False Premise
- 22 Reasoning
- 21 Mathematics
- 22 Coding
- 25 Instruction Following

Total: **250**

## Highest-priority failures
1. Abstention
2. False/fabricated premise correction
3. Unsupported detail suppression
4. Numerical reliability
5. Repetition/degeneration
6. Ambiguity qualification

## Important
Do not change the engine before the fresh-PC untouched baseline is recorded.
