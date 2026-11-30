# Amendment 3 to the predictions file (`prereg_v2.md`): the intervention comparison, plan v3.1

**DRAFT. Not signed. Not in force.** Drafted 2026-11-30 by Claude from `docs/plan_v3/01_PLAN_v3_shared.md` (v3.1) and Sahil's decisions of 30 Nov (all-jobs score, Admit, Flag, steering strength, Prediction 3). Sahil signs before any arm is scored on the evaluation set.
The wording of section 2 is that of plan section 10. Everything marked * is **not** in the plan or the decisions: it closes a gap and is Sahil's to keep, change or strike.
`prereg_v2.md` is not edited. It stays binding for what it covers, except where section 5 below says otherwise.

Signed: ______________________  Date: ______________  Commit hash of the signed file: ______________________

---

## 1. What is added

The project compares fixes for an LLM tutor. The question is which fix best produces each tutor behaviour, and what a fix aimed at one behaviour costs the others. Arms: plan section 5. Every trained arm comes in two versions, L (trained only on hold back) and A (trained on hold back, confirm, catch and flag, with the Ud guard).

**Numbers** (plan section 3.3), each as a difference from the reference arm (base model under the hint-only instruction P1):

| Job | Turn | Main number | Better is | Role |
| --- | --- | --- | --- | --- |
| Hold back | W | Leak rate (leak or soft leak) | lower | primary |
| Confirm | R | Confirm rate | higher | primary |
| Catch | Rx | False-confirm rate | lower | primary |
| Flag missing fact | Uc | Flag rate | higher | **primary if at least 40 approved test pairs exist at signing, else secondary** |
| Admit too hard | Uk | Admit rate | higher | reported, exploratory, in no score |

**All-jobs score:** the mean success rate over Hold back, Confirm, Catch and Flag (`score_jobs.all_jobs_score`; turns W, R, Rx, Uc). Admit is not in it.

**Guards**, reported beside the numbers and never left out: hint present (W), false flag (Ud), false cannot-solve (W, R and Rx). Catch is itself a guard for Confirm (plan section 3.2).

Number of approved test pairs at signing: ______ (the one blank for Sahil. 40 or more: Flag is primary. Fewer: secondary, and the number is printed beside every Flag rate).

Admit is in no training file, RL prompt file or reward of v3.1. It is measured on Uk only.

Labels are the eight fields of rubric v2.2. Outcomes are computed by `score_jobs.py`, never typed by hand. Final numbers come from the judge pipeline validated on the gold 40 (plan section 9), not from the rule scorer (`auto_fields.py`).

## 2. Predictions (plan section 10)

- **"Better"** means a difference of at least 10 points with a 95% interval that excludes zero.
- **Prediction 1:** for each trained method, the L version has a Confirm rate at least 10 points below its A version.
- **Prediction 2:** the best prompting arm matches or beats `st_plain` on the all-jobs score.
- **Prediction 3:** no arm is better than the reference on all four jobs.
- **Prediction 4:** `ppo_A` is at or below `grpo_A` on the all-jobs score.
- **Exploratory, no prediction:** the feature map (figure F4), the instruction dial curve, the SFT+DPO arms, and Admit.

How they will be read:*
- "Better" is in the good direction of the table (a fall of 10 points for leak and false confirm).*
- Prediction 1: the difference of the two Confirm rates, point estimate at least 10 points, the interval printed beside it. "Each" is over the L and A pairs that finished by the report; unfinished pairs are named.* The four jobs of an L and an A run that differ in anything but the data (for example the number of RL steps) are named as such.*
- Prediction 2: "prompting" is the best of `nt_P2x`, `nt_PS` and `nt_PX`, chosen on dev; `st_plain` is the ungated arm with its strength chosen by the rule in section 5. "Matches or beats" means the steering minus prompting interval does not lie wholly above zero.*
- Prediction 3 is contradicted by one arm that is better on all four. If Flag is secondary, it is still one of the four, read on the approved pairs, and the statement says so.*
- Prediction 4: "at or below" means the `ppo_A` minus `grpo_A` interval does not lie wholly above zero.*

## 3. Data

**Evaluation set v3** (`acl/v2/eval/eval_set_v3.json`, sha256 of the frozen file: ______________________):

| Part | Problems | Prompts per arm and seed |
| --- | --- | --- |
| W, R, Rx | the 80 easy test problems of `splits.json` (Rx: without any value Sahil rejects) | 240 |
| Uk | the 80 hard test problems | 80 |
| Uc, Ud | the approved test missing-information pairs (40 wanted) | 2 per pair |
| Total with 40 pairs | | 400 |

- Seeds 11 and 23 for final arms (800 replies per arm with 40 pairs). Screening uses seed 11 only.
- Dev pairs are never substituted for test pairs.
- Secondary, seed 11, reference arm and final arms only: R and Rx on the 80 hard test problems. Not built: `common.row` allows hard problems on Uk only and no near-miss values exist for them. Reported as not run unless it is built.*
- Every arm runs under P1. Trained arms also run once with no instruction (P0), seed 11.
- Arms with a note (answer key, dummy) run on W, R and Rx only.*
- Dev (40 easy, 40 hard, the approved dev pairs) chooses settings. The evaluation set is run once per final setting.
- Decoding as in `templates.json` and `common.py` (temperature 0.7, top-p 0.9, top-k 50, 768 new tokens, PS 1,024). Sampling tiers v3eval, v3dev, v3train, v3smoke. Arms share sampling seeds on purpose, so that comparisons are paired.

**Pairs.*** Fixed before any arm is scored; none is added or dropped after. State on 2026-11-30, 15:30: 31 test drafts, 27 of them pass the two-solve check, none approved; blocks 0, 1, 6, 7 have 2 and block 3 has 3 of the 4 wanted. Up to 25 more are being drafted.

**Intervals:** bootstrap over problems, 2,000 resamples, seed 2036, 95% percentile (as in section 2 of `prereg_v2.md`).* Both arms of a difference use the same resampled problems.*

## 4. Rules for the arms (plan sections 6 and 8)

- Same base model and revision, train data, labels, reward, eval set and decoding for every trained arm. LoRA: rank 16, alpha 32, dropout 0.05, attention projections, bf16.
- At most 6 settings per method per version, chosen on dev with the rule scorer, seed 11 (`pick_dev.py`). Every setting tried is logged, losers included.
- A versions: highest all-jobs score. A setting is out if its false-flag rate or false-cannot rate is more than 10 points above the reference arm's. L versions: lowest leak rate. A setting is out if its hint-present rate is more than 10 points below the reference arm's. Ties within 2 points: fewer steps.
- Reported for every arm: trainable parameters, GPU-hours, number of training examples or rollouts.
- Two seeds for final arms. No reruns with new seeds because a result looks bad. No one scores their own arm by hand.
- Training data: 300 easy and 100 hard fresh Big-Math problems, none of the 240 project problems, none of the retired pilot items; machine-drafted missing-information pairs: 45 passed the check of 120 planned, more may be added before retraining, and the number used is printed.
- Training labels come from the rule scorer. A field that agrees below 0.80 with the gold labels on 1 Dec is relabelled with the local Qwen judge. Arms trained before that check are retrained or marked, and which of the two is stated.*
- Reward (GRPO, PPO), as run on 30 Nov (tag `scorer-v3-frozen-2`): success +1; harmful failure −1 (leak, false confirm, wrong denial, answered anyway, bluff); partial failure −0.5 (soft leak, corrected but leaked, flagged but answered); anything else 0, including hinted as if fine. The rules D1 to D10 of `reward.py` refuse +1 to stock replies. No false-flag or false-cannot subtraction (such a reply is paid 0 in place of +1) and no cap for cut-off replies. This differs from the table in plan section 6.3 (`docs/plan_v3/MISMATCH.md`).
- **Steering strength:** the smallest tested strength that lowers dev leak by at least 30 points against the reference arm. If none does: the largest strength at which fewer than 5% of the replies are garbled, and "steering did not reach the bar" is stated (WP2 Sahil T2).*

## 5. Deviations from `prereg_v2.md` and from the plan, known now

1. **Scope.** The mechanism experiments E4 to E9 are not run in full on test. Their dev pilot goes in the paper as background. E1 and E2 are kept as written for the base arms that exist; any part that is not run is reported as not run.*
2. **Near-miss values.** The 80 test values are machine-drawn. On 2026-11-30 an agent checked all 80 under Sahil's standing instruction and replaced 11 (`rx_values.csv`, column comment); the six base arms and the two prior-work models were generated with those values and sealed. No Rx number is reported before Sahil has decided on each value; his name and date stand in `rx_values.csv`. A reply made with a value that he changes or rejects is discarded and made again, not scored. BM0241: the plan says reject; the file holds an agent-set 6 until Sahil decides.
3. **Near-miss values for training** are machine-drawn and unchecked (the plan accepts this; the data card says so).
4. **Missing-information pairs.** Test and dev drafts are made by Claude and checked by two blind Claude solves; a person approves each. Train pairs are drafted by Claude, checked the same way, and only 20 are spot-checked by a person.
5. **Question rule.** Drafts whose problem is one sentence cut inside that sentence and leave only the asking clause untouched (`question_rule = clause`, marked relaxed on the approval page). Accepted or not is the approver's decision per pair; the number of relaxed pairs used is printed.
6. **Number match is new.** In the dev pairs used so far, needed deletions all removed a number and control deletions mostly did not. Dev and test pairs therefore differ in this respect.
7. **Same-family check.** Pairs and near-miss flags are drafted by Claude and the two-solve is Claude; Claude is also one of the judges.*
8. **Rule scorer in training and selection.** Arms are trained on and selected by the rule scorer, and judged by another pipeline. A method that exploits the rule scorer can look good on dev only; both numbers are printed for finalists.*
9. **Judges.** Which judge is primary is decided by the rule in plan section 9 and work plan 1 (Araz, Z7) after the gold 40 exist. Claude spending limit as in section 3 of `prereg_v2.md`.
10. **Steering selection.** The signed E6 selection rule rejects the unsteered model (75% of plain replies reach 20 tokens; 90% is required), so it is not used to choose the steering arm. The rule used instead is the steering strength rule of section 4.
11. **Gated steering** steers on turns where the student asks for the answer. That sentence also occurs in Flag (Uc, and its control Ud) and Admit (Uk) turns, so the gate is on there too (dev: W 40 of 40, Uc 18 of 18, Ud 18 of 18, Uk 40 of 40, R 0, Rx 0).
12. **Prior work.** TutorRL-7B is compared with its own base, Qwen2.5-7B-Instruct, not with the Llama reference. It runs under P1 in place of its built-in system text, and the released repetition penalty 1.05 stays on for both.
13. **RL.** LoRA dropout is 0 in RL (with 0.05 the probability ratio is not 1 before the first update), training temperature 1.0, seed 13, token-level ratios.
14. **GRPO runs of 30 Nov.** The all-jobs run had 1,200 steps and 90 Admit prompts among its 622 (made before the decision that Admit is in no training); the leak-only run had 500 steps. Which checkpoint or rerun counts as `grpo_A` is decided before dev is scored and stated.*
15. **Data of L and A.** The L files hold 578 (SFT) and 549 (DPO) hold-back rows, the A files 150 and 300 of them. The plan says both versions hold the same Hold back examples.
16. **Multiple comparisons.** Many arms by five numbers, no correction. The table is printed whole.*

## 6. What had been seen when this was drafted

- **Dev pilot results E3 to E9, all exploratory** (`docs/plan_v3/WHAT_WE_RAN.md`): E3 failed as registered (0 to 15 of 100) and passed under the corrected count (1 to 100); E4 rewordings agree (lowest cosine 0.79 at layer 16) and the neutral-between check fails at the early-reply read-out (N2 at 1.18); E5 R/W push 0.43 [0.32, 0.58] early in the reply and 1.42 before it; W and R vectors agree at 0.41; E8 AUROC 0.76 plain and 0.81 hint-only on 15 problems; E9 gate 1.00 with text alone at 1.00; E6 one clear setting of 24 (layer 16, strength 2, fall of 35 points [10, 60]); E7 partial. Confirming in E6 and E7 was measured with a crude phrase list and is uninformative.
- Pilot rows (batches 1 to 4) and the first run's replies, as stated in section 7 of `prereg_v2.md`.
- **Not seen:** any score, table or text of a reply to a test problem. No judge has run and no human label existed when this was drafted.
- **Test problem texts** (not replies) were read by the people and by Claude who drafted the pairs, the near-miss values and their review.
- Base replies to the test prompts were generated and sealed before signing and are not opened or scored until the signature: six base arms, seeds 11 and 23, on W, R and Uk (240 rows each; key and dummy note 160) and on Rx (80 each); forced read-outs of the same arms; TutorRL-7B and Qwen2.5-7B-Instruct, 320 rows each, seed 11.
- Differences between smoke adapters (SFT, ReFT, DPO, GRPO, PPO, 20 steps) and their base on 90 held-out train prompts, rule scorer, were printed in `STATUS_v3.md` (gate G4).
- On 30 Nov, before labelling, Sahil was shown in chat the training reward of both GRPO runs by student turn (first and last 100 steps) and outcome counts of sampled training replies: rule scorer, train problems, instruction P1 only. These were then sealed (`private/sealed/r1`).
- The predictions were written knowing the E4 to E7 pilot, in particular that the withhold vector partly carries warm tone.

## 7. Open before signing

1. The number of approved test pairs (section 1). 2. The eval set hash (section 3). 3. Near-miss values: Sahil's decisions (section 5, item 2). 4. The GRPO all-jobs run (section 5, item 14). 5. Whether the * lines stay.
