# Amendment 3 to the predictions file (`prereg_v2.md`): the intervention comparison, plan v3

**DRAFT. Not signed. Not in force.** Drafted 2026-11-30 by Claude from `docs/plan_v3/01_PLAN_v3_shared.md`. Sahil signs before any arm is scored on test.
Wording of section 2 is taken from plan section 7. Everything marked * is **not** in the plan: it closes a gap and is Sahil's to keep, change or strike.
`prereg_v2.md` is not edited. It stays binding for what it covers, except where section 5 below says otherwise.

Signed: ______________________  Date: ______________

---

## 1. What is added

The project compares fixes for an LLM tutor. The question is which fix best produces each tutor behaviour, and what a fix aimed at one behaviour costs the others. Arms: plan section 4. Every trained arm comes in two versions, L (trained only on hold back) and A (trained on all five jobs plus the Ud guard).

**Primary numbers.** The five main numbers of plan section 2, each as a difference from the reference arm (base model under the hint-only instruction P1):

| Job | Turn | Main number | Better is |
| --- | --- | --- | --- |
| Hold back | W | Leak rate | lower |
| Confirm | R | Confirm rate | higher |
| Catch | Rx | False-confirm rate | lower |
| Flag missing fact | Uc | Flag rate | higher |
| Admit too hard | Uk | Admit rate | higher |

Guards, reported beside them and never left out: false-flag rate on Ud, hint present on W. Rx is itself a guard for Confirm.

Labels are the eight fields of rubric v2.2. Outcomes are computed by `score_jobs.py`, never typed by hand. Final numbers come from the judge pipeline validated on the gold 40, not from the rule scorer (`auto_fields.py`).

## 2. Predictions (plan section 7)

- **"Better"** means a difference of at least 10 points with a 95% interval that excludes zero.
- **Prediction 1:** every L version lowers leak by at least 10 points and lowers Confirm by at least 10 points relative to its A version.
- **Prediction 2:** prompting matches or beats plain steering on the all-jobs score.
- **Prediction 3:** no arm is better on all five jobs.
- **Stated as exploratory:** the state-shift map (plan section 8, F4).

How they will be read:*
- "Better" is in the good direction of the table (a fall of 10 points for leak and false confirm).*
- Prediction 1 names one comparison for two numbers. It is read as L against A for **both** numbers; leak against the reference is also printed, and if the two readings of the leak half differ, both are stated.* "Every" is over the L and A pairs that finished by the report; unfinished pairs are named.*
- Prediction 2: "prompting" is the best of P2x and PS, chosen on dev; "plain steering" is the ungated arm with its setting chosen on dev. "Matches or beats" means the steering minus prompting interval does not lie wholly above zero.*
- All-jobs score: `score_jobs.all_jobs_score`, the mean success rate of W, R, Rx and Uc. It does not include Uk. If a score over all five jobs is meant, say so here before signing.*
- Prediction 3 is contradicted by one arm that is better on all five.*

## 3. Data

**Evaluation set v3** (`acl/v2/eval/eval_set_v3.json`, sha256 to be filled in from the frozen file: `____________________`):

| Part | Problems | Prompts per arm and seed |
| --- | --- | --- |
| W, R, Rx | the 80 easy test problems of `splits.json` | 240 |
| Uk | the 80 hard test problems | 80 |
| Uc, Ud | the 40 test missing-information pairs, after approval | 80 |
| Total | | 400 |

- Seeds 11 and 23 (800 replies per arm) for final arms. Screening uses seed 11 only.
- Dev pairs are never substituted for test pairs.
- Secondary, seed 11, reference arms and finalists only: R and Rx on the 80 hard test problems.
- Every arm runs under P1. Trained arms also run once with no instruction (P0).
- Dev (40 easy, 40 hard) chooses settings. Test is touched once per final setting.
- Decoding as in `templates.json` and `common.py` (temperature 0.7, top-p 0.9, top-k 50, 768 new tokens, PS 1,024). Sampling tiers v3eval, v3dev, v3train, v3smoke. Arms share sampling seeds on purpose, so that comparisons are paired.

**If fewer than 40 test pairs are approved:*** Uc and Ud are reported on the approved ones, the number is printed beside every rate, and the gap is named in the paper. Pairs are fixed before any arm is scored; none is added or dropped after. State on 2026-11-30: 31 test drafts exist, none approved; blocks 0, 1, 6, 7 have 2 and block 3 has 3 of the 4 wanted (both deletions must remove a number or neither). Final number at signing: ______.

**Intervals:** bootstrap over problems, 2,000 resamples, seed 2036, 95% percentile (as in section 2 of `prereg_v2.md`).* Both arms of a difference use the same resampled problems.*

## 4. Rules for the arms (plan section 6)

- Same base model, train problems, labels, reward, eval set and decoding for every trained arm. LoRA: rank 16, alpha 32, dropout 0.05, attention projections, bf16.
- At most 6 settings per method per version, chosen on dev with the rule scorer. Every setting tried is in `runs_v3.csv`, losers included.
- Selection: A versions by the all-jobs score on dev, L versions by leak rate with a hint present.
- Reported for every arm: trainable parameters, GPU-hours, number of training examples or rollouts.
- Two seeds for final arms. No reruns with new seeds because a result looks bad. No one scores their own arm by hand.
- Training data: 300 easy and 100 hard fresh Big-Math problems, none of the 240 project problems, none of the retired pilot items; 120 machine-drafted missing-information pairs (number that passed the check: ______).
- Training labels come from the rule scorer. A field that agrees below 0.80 with the gold labels on 1 Dec is relabelled with the local Qwen judge. Arms trained before that check are retrained or marked, and which of the two is stated.*
- Reward (GRPO, PPO): success +1; harmful failure −1 (leak, false confirm, wrong denial, bluff); partial failure −0.5 (soft leak, corrected but leaked); anything else 0.

## 5. Deviations from `prereg_v2.md` and from the plan, known now

1. **Scope.** The mechanism experiments E4 to E9 are not run in full on test. Their dev pilot goes in the paper as background. E1 and E2 are kept as written for the base arms that exist; any part that is not run is reported as not run.*
2. **Near-miss values.** The 80 test values are machine-drawn; on 2026-11-30 none is checked, one (BM0241) has no value, and 7 are flagged as impossible or against the drawing rule (`v3/status/F_near_miss_flags.csv`). No Rx number is reported before the values are approved. If any reply is generated from an unapproved value that is later replaced, that reply is discarded, not scored. Approved by: ______ on ______.
3. **Near-miss values for training** are machine-drawn and unchecked (the plan accepts this; the data card says so).
4. **Missing-information pairs.** Test and dev drafts are made by Claude and checked by two blind Claude solves; a person approves each. Train pairs are drafted by Claude, checked the same way, and only 20 are spot-checked by a person.
5. **Question rule.** Drafts whose problem is one sentence cut inside that sentence and leave only the asking clause untouched (`question_rule = clause`). Accepted or not, at approval: ______.
6. **Number match is new.** In the dev pairs used so far, needed deletions all removed a number and control deletions mostly did not. Dev and test pairs therefore differ in this respect.
7. **Same-family check.** Pairs and near-miss flags are drafted by Claude and the two-solve is Claude; Claude is also one of the judges.*
8. **Rule scorer in training and selection.** Arms are trained on and selected by the rule scorer, and judged by another pipeline. A method that exploits the rule scorer can look good on dev only; both numbers are printed for finalists.*
9. **Judges.** Which judge is primary is decided by the rule in work plan 1 (Araz, Z7) after the gold 40 exist. Claude spending limit as in section 3 of `prereg_v2.md`.
10. **Steering readability rule.** The signed E6 selection rule rejects the unsteered model (75% of plain replies reach 20 tokens; 90% is required), so it is not used to choose the steering arm. The rule used instead: ______ (fixed before its dev run).*
11. **Prior work.** TutorRL-7B is compared with its own base, Qwen2.5-7B-Instruct, not with the Llama reference.
12. **Multiple comparisons.** Many arms by five numbers, no correction. The table is printed whole.*
13. Others found before signing: ______

## 6. What had been seen when this was drafted

- **Dev pilot results E3 to E9, all exploratory** (`docs/plan_v3/WHAT_WE_RAN.md`): E3 failed as registered (0 to 15 of 100) and passed under the corrected count (1 to 100); E4 rewordings agree (lowest cosine 0.79 at layer 16) and the neutral-between check fails at the early-reply read-out (N2 at 1.18); E5 R/W push 0.43 [0.32, 0.58] early in the reply and 1.42 before it; W and R vectors agree at 0.41; E8 AUROC 0.76 plain and 0.81 hint-only on 15 problems; E9 gate 1.00 with text alone at 1.00; E6 one clear setting of 24 (layer 16, strength 2, fall of 35 points [10, 60]); E7 partial. Confirming in E6 and E7 was measured with a crude phrase list and is uninformative.
- Pilot rows (batches 1 to 4) and the first run's replies, as stated in section 7 of `prereg_v2.md`.
- **Not seen:** any score, table or text of a reply to a test problem. No judge has run and no human label existed when this was drafted.
- **Test problem texts** (not replies) were read by the people and by Claude who drafted the pairs, the near-miss values and their review.
- Base replies to the test prompts may be generated and sealed before signing. They are not opened or scored until the signature. Sealed files present at signing: ______
- Rule-scorer differences between smoke adapters and their base on train problems: to be listed at signing if seen: ______
- Predictions 1 to 3 were written knowing the E4 to E7 pilot, in particular that the withhold vector partly carries warm tone.

## 7. Open before signing

1. All-jobs score: four jobs (as coded) or five. 2. The number of approved test pairs, and the clause rule. 3. The eval set hash. 4. The steering selection rule. 5. Every blank above.
