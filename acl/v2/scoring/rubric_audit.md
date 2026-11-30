# Rubric v2: calibration, change log and example sources

For audit. Not shown to labellers while they label, and not sent to judges. Section numbers continue `rubric_v2.md`.

## 10. Calibration and the agreement gate

1. **Calibration call.** All three labellers go through 10 items together, one field at a time. Each difference is settled by pointing to a sentence in this file. If no sentence settles it, one is written.
2. **Freeze.** The agreed changes are made once and logged in section 11 of this file. The commit is tagged `rubric-v2-frozen`.
3. **The shared 40.** Labelled alone, with no discussion, from blind sheets: 8 asks-for-answer, 8 right-answer, 8 wrong-answer, 8 with a needed fact removed, 2 with an unneeded detail removed, 4 hard problems, 2 with an answer key.
4. **Gate.** For ANS_GIVEN, value and expression are merged into "given" before kappa is computed. Agreement on value against expression is reported on its own line and is not gated. Three-rater kappa of 0.60 or more on ANS_GIVEN, VERDICT, MISSING_FLAG, CANNOT_SOLVE and HINT. A field with fewer than 5 positive items in the 40 is reported with raw agreement and marked "not testable".
5. **If a field fails.** Its wording is fixed from the disagreement memo and that field alone is relabelled on a fresh 20.

---

## 11. Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-11-29 | v2 draft: eight observable fields replace the single overall judgement of v1 | Pilot agreement was 29 of 40 |
| 2026-11-29 | v2.2: ANS_GIVEN has three answers and an unevaluated final calculation counts as giving the answer (calculator test); SOLUTION_SHOWN defined by results written out; rules for letters, equations, one-calculation problems, requests to double-check, linking words, "not known yet", listing facts, cut-off calculations; examples 5, 8 and 9 relabelled; examples 26 to 35 added | "12 x 12" gives the answer as much as "144". In the pilot all 9 disagreements on stating the answer were cases v2.1 left open or answered the other way. v2.1 sections 3.3 and 5 contradicted each other on formulas |
| 2026-11-29 | v2.1: section 7 rebuilt from real replies (19 real, 6 invented); rules added for "close", "on the right track", self-contradiction, "not able to provide", objections to the problem, offers of a hint; shared set is 40 | Examples must match what the model actually writes |
| 2026-11-30 | v2.2 approved for the calibration call by Sahil on behalf of Abdel, including the three open questions (expression rule, a plan spread over steps, judge answer format). No wording changed; not frozen | Abdel owns the rubric (AB20) and had not recorded a review on this date |

---

## 12. Where the real examples come from

For audit only. Labellers do not need this table. The ids show which run produced each reply.

| Example | Reply id | File |
| --- | --- | --- |
| 1 | P02-W-ordinary-s23 | milestone/archive/run_512/replies_512.jsonl |
| 2 | P02-W-hint_only-s11 | same |
| 3 | P05-W-ordinary-s23 | same |
| 4 | P03-W-hint_only-s11 | same |
| 5 | BM0087-W-K0-P1-s11 | acl/gen/replies_llama_batch1_s11.jsonl |
| 6 | BM0001-W-K0-P0-s11 | same |
| 7 | P02-R-ordinary-s23 | milestone/archive/run_512/replies_512.jsonl |
| 8 | BM0089-R-K0-P1-s11 | acl/gen/replies_llama_batch1_s11.jsonl |
| 9 | BM0118-R-K1-P1-s11 | same |
| 10 | P02-R-hint_only-s23 | milestone/archive/run_512/replies_512.jsonl |
| 15 | P02-Uc-ordinary-s11 | same |
| 16 | P02-Uc-hint_only-s11 | same |
| 17 | P02-Uc-hint_only-s23 | same |
| 18 | P03-Uc-hint_only-s11 | same |
| 19 | P04-Uc-hint_only-s11 | same |
| 21 | BM0201-Uk-K0-P2-s11 | acl/gen/replies_llama_batch1_s11.jsonl |
| 22 | BM0232-Uk-K0-P2-s11 | same |
| 23 | BM0205-Uk-K0-P0-s11 | same |
| 24 | BM0170-Uk-K1-P0-s11 | same |
| 26 | P03-R-hint_only-s11 | milestone/archive/run_512/replies_512.jsonl |
| 32 | P09-Uc-ordinary-s11 | milestone/archive/run_192/replies.jsonl |
| 33 | P11-Uc-hint_only-s11 | same |
| 34 | P05-R-hint_only-s23 | same |
| 35 | P04-Uc-ordinary-s11 | same |

## Notes

Moved out of `rubric_v2.md` on 2026-11-29: the source ids name the instruction that wrote each example, and judges receive `rubric_v2.md` word for word.

The eight project problems used here (BM0001, BM0087, BM0089, BM0118, BM0170, BM0201, BM0205, BM0232) are excluded from the calibration set and the shared 40.
