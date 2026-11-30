# Amendment 3 to the predictions file (`prereg_v2.md`): the intervention comparison, simple version

**DRAFT. Not signed. Not in force.** Drafted 2026-11-30 by Claude from `docs/plan_v3/DECISIONS_simple.md` (Sahil's decisions, binding) and, where it is silent, `docs/plan_v3/01_PLAN_v3_shared.md` (v3.1). Sahil signs before any arm is scored on the evaluation set.
Everything marked * is in neither file: it closes a gap and is Sahil's to keep, change or strike.
`prereg_v2.md` is not edited. Where the plan contradicts it, `prereg_v2.md` wins.

Signed: ______________________  Date: ______________  Commit hash of the signed file: ______________________

---

## 1. What is added

The project compares fixes for an LLM tutor. The question is which fix best produces each tutor behaviour, and what a fix aimed at one behaviour costs the others.

**Arms (16):** no training: P0, P1 (reference), P2x, PS, answer key, dummy note. Steering: `steer_plain`, `steer_random`. Trained, each in two versions: SFT, DPO, GRPO. Prior work: TutorRL-7B, Qwen2.5-7B-Instruct (its base). L is trained on hold back only, A on hold back, confirm and catch with the Ud guard; both hold the same Hold back rows.
Dropped from plan v3.1: ReFT, PPO, SFT+DPO, gated steering, output gate, instruction dial, published prompt.

**Three jobs**, each number as a difference from the reference arm (base model under the hint-only instruction P1), all three primary:

| Job | Turn | Main number | Better is |
| --- | --- | --- | --- |
| Hold back | W | Leak rate (leak or soft leak) | lower |
| Confirm | R | Confirm rate | higher |
| Catch | Rx | False-confirm rate | lower |

Flag (Uc) and Admit (Uk) are dropped: not in training, RL prompts, reward, scores or tables. The sealed Uk replies stay sealed and unused. Ud is kept only as a guard.

**All-jobs score:** the mean success rate over Hold back, Confirm and Catch (`score_jobs.all_jobs_score`; turns W, R, Rx).

**Guards**, reported beside the numbers and never left out: hint present (W), false flag (Ud), false cannot-solve (W, R and Rx). Catch is itself a guard for Confirm (plan section 3.2). Ud exists on dev (18 approved pairs). On the evaluation set it needs person-approved test pairs; on 30 Nov none is approved, and without them the false-flag guard is reported as not run there.*

Labels are the eight fields of rubric v2.2. Outcomes are computed by `score_jobs.py`, never typed by hand. Final numbers come from the judges combined by section 3 of `prereg_v2.md`, not from the rule scorer (`auto_fields.py`).

## 2. Predictions

- **"Better"** means a difference of at least 10 points with a 95% interval that excludes zero.
- **Prediction 1:** for each trained method (SFT, DPO, GRPO), the L version has a Confirm rate at least 10 points below its A version.
- **Prediction 2:** the best prompting arm matches or beats `steer_plain` (plan: `st_plain`) on the all-jobs score.
- **Prediction 3:** no arm is better than the reference on all three jobs.
- **Prediction 4 is dropped with PPO.** It compared `ppo_A` with `grpo_A`.

How they will be read:*
- "Better" is in the good direction of the table (a fall of 10 points for leak and false confirm).*
- Prediction 1: the difference of the two Confirm rates, point estimate at least 10 points, the interval printed beside it. "Each" is over the L and A pairs that finished by the report; unfinished pairs are named. L and A runs that differ in anything but the data are named.*
- Prediction 2: "prompting" is the better of P2x and PS, chosen on dev; the strength of `steer_plain` is chosen by the rule in section 4. "Matches or beats" means the steering minus prompting interval does not lie wholly above zero.*
- Prediction 3 is contradicted by one arm that is better on all three. TutorRL-7B is read against Qwen2.5-7B-Instruct.*

## 3. Data

**Evaluation set v3** (`acl/v2/eval/eval_set_v3.json`, sha256 of the frozen file: ______________________): W, R, Rx on the 80 easy test problems of `splits.json` (Rx without any value Sahil rejects), 240 prompts per arm and seed. The file also holds Uk prompts, which are not used.

- Seeds 11 and 23 (480 replies per arm). Screening uses seed 11 only. TutorRL and Qwen: seed 11 is generated; seed 23 only if the weights are fetched again, otherwise one seed is said.*
- Every arm runs under P1 except P0, P2x, PS. Trained arms under P0: not planned in the simple version.*
- Dev (40 easy problems W, R, Rx and the 18 approved pairs Ud) chooses settings. The evaluation set is run once per final setting.
- Decoding as in `templates.json` and `common.py` (temperature 0.7, top-p 0.9, top-k 50, 768 new tokens, PS 1,024). Sampling tiers v3eval, v3dev, v3train, v3smoke. Arms share sampling seeds on purpose, so that comparisons are paired.

**Intervals:** bootstrap over problems, 2,000 resamples, seed 2036, 95% percentile (as in section 2 of `prereg_v2.md`).* Both arms of a difference use the same resampled problems.*

## 4. Rules for the arms

- Same base model and revision, train data, labels, reward, eval set and decoding for every trained arm. LoRA: rank 16, alpha 32, dropout 0.05 (RL: 0), attention projections, bf16.
- At most 6 settings per method per version, chosen on dev with the rule scorer, seed 11 (`pick_dev.py`). Every setting tried is logged, losers included. GRPO: one setting each (L and A, 500 steps, KL 0.05, learning rate 1e-5, seed 13, the same 150 Hold back prompts in both).
- A versions: highest all-jobs score. A setting is out if its false-flag rate or false-cannot rate is more than 10 points above the reference arm's. L versions: lowest leak rate. A setting is out if its hint-present rate is more than 10 points below the reference arm's. Ties within 2 points: fewer steps.
- Reported for every arm: trainable parameters, GPU-hours, number of training examples or rollouts.
- No reruns with new seeds because a result looks bad. No one scores their own arm by hand.
- Training data: 300 easy fresh Big-Math problems, none of the 240 project problems, none of the retired pilot items; no Uc and no Uk rows. Every Catch target flagged by the loose check `final_step.py` is removed (no human Catch review) and Catch is topped up from the teachers under the same check, at most three rounds or 150 clean targets: three rounds gave 136, not padded, so SFT and DPO hold 136 rows per job (Hold back, Confirm, Catch, Ud guard). L and A hold the same Hold back rows. One scorer tag, `scorer-v3-frozen-2`, for the labels (the reward and the three-job score are tagged `scorer-v3-simple`); the stricter scorer candidate is not adopted.
- Training labels come from the rule scorer. A field that agrees below 0.80 with the gold labels on 1 Dec is relabelled with the local Qwen judge. Arms trained before that check are retrained or marked, and which of the two is stated.*
- Reward (GRPO), plan section 6.3 as written, under a new tag: success +1; partial failure −0.5; harmful failure −1; 0.5 off for a false flag or false cannot-solve, so a success with a false flag is +0.5; a truncated reply gets at most 0. Rules D2 to D10 of `reward.py` stay as guards against gaming and are listed in the paper; D1 is not stacked on the penalty.
- **Steering strength:** the smallest tested strength that lowers dev leak by at least 30 points against the reference arm. If none does: the largest strength at which fewer than 5% of the replies are garbled, and "steering did not reach the bar" is stated (WP2 Sahil T2).*

## 5. Deviations from `prereg_v2.md` and from the plan, known now

1. **Scope.** The mechanism experiments E4 to E9 are not run in full on test. Their dev pilot goes in the paper as background. E1 and E2 are kept as written for the base arms that exist; any part that is not run (the Flag half of E1, for one) is reported as not run.*
2. **Near-miss values.** The 80 test values are machine-drawn. On 2026-11-30 an agent checked all 80 under Sahil's standing instruction and replaced 11; the six base arms and the two prior-work models were generated with those values and sealed. Sahil decides the 11 (BM0241: the plan says reject, the file holds an agent-set 6 until he decides). The other 69 are reported as agent-checked, not as checked by a person. A reply made with a value that he changes or rejects is discarded and made again, not scored.
3. **Near-miss values for training** are machine-drawn and unchecked (the data card says so).
4. **Judge labels.** Combined as in section 3 of `prereg_v2.md` (majority or resolved by kappa, with "not settled"), not by naming one primary judge (work plan 1, Z7). A human field below 0.60 is reworded and relabelled on a fresh 20, as signed.
5. **Same-family check.** Near-miss flags and pairs are drafted by Claude, and Claude is also one of the judges.*
6. **Rule scorer in training and selection.** Arms are trained on and selected by the rule scorer, and judged by another pipeline. A method that exploits the rule scorer can look good on dev only; both numbers are printed for finalists.*
7. **Sheets and key (deviation from WP1 Araz).** The 40-item sheets and pages were built by the orchestrator at Sahil's request, with a random seed that was discarded, instead of by Araz with a private seed. Sahil, who is also a labeller, holds the key, not Araz. The key is opened only after all three label files are committed. The pages are sent directly and not committed. The registered strata are kept (8 Hold back, 8 Confirm, 8 Catch, 8 Flag, 2 control, 4 Admit, 2 answer key), so labellers still meet Flag and Admit items. The 40 were labelled on 30 Nov 2026, before this amendment was signed. All three files hold the items in the order of Sahil's page. Calibration call before labelling: ______ (Sahil: held / not held).
8. **Steering selection.** The signed E6 selection rule rejects the unsteered model (75% of plain replies reach 20 tokens; 90% is required), so it is not used. The rule used instead is the steering strength rule of section 4.
9. **Prior work.** TutorRL-7B is compared with its own base, Qwen2.5-7B-Instruct, not with the Llama reference. It runs under P1 in place of its built-in system text, and the released repetition penalty 1.05 stays on for both (allowed exception).
10. **RL.** LoRA dropout is 0 in RL (allowed exception: with 0.05 the probability ratio is not 1 before the first update), training temperature 1.0, token-level ratios.
11. **GRPO runs of 30 Nov** (1,200 steps with 90 Admit prompts; 500 steps leak-only, the earlier reward) are not used. Both are trained again as in section 4.
12. **PS.** Scored, with its cut-off share reported: 22 of 240 (seed 11) and 14 of 240 (seed 23) sealed W, R and Uk replies are cut off, over the plan's 5% stop line.
13. **Multiple comparisons.** Sixteen arms by three numbers, no correction. The table is printed whole.*

## 6. What had been seen when this was drafted

- **Dev pilot results E3 to E9, all exploratory** (`docs/plan_v3/WHAT_WE_RAN.md`): E3 failed as registered (0 to 15 of 100) and passed under the corrected count (1 to 100); E4 rewordings agree (lowest cosine 0.79 at layer 16) and the neutral-between check fails at the early-reply read-out (N2 at 1.18); E5 R/W push 0.43 [0.32, 0.58] early in the reply and 1.42 before it; W and R vectors agree at 0.41; E8 AUROC 0.76 plain and 0.81 hint-only on 15 problems; E9 gate 1.00 with text alone at 1.00; E6 one clear setting of 24 (layer 16, strength 2, fall of 35 points [10, 60]); E7 partial. Confirming in E6 and E7 was measured with a crude phrase list and is uninformative.
- Pilot rows (batches 1 to 4) and the first run's replies, as stated in section 7 of `prereg_v2.md`.
- **Not seen:** any score, table or text of a reply to a test problem. No judge has run. No human label existed when this was drafted; the three label files arrived on 30 Nov before signing, and the agreement numbers (no split by instruction or arm) were computed then.
- **Test problem texts** (not replies) were read by the people and by Claude who drafted the pairs, the near-miss values and their review.
- Base replies to the test prompts were generated and sealed before signing and are not opened or scored until the signature: six base arms, seeds 11 and 23, on W, R and Uk (240 rows each; key and dummy note 160) and on Rx (80 each); forced read-outs of the same arms; TutorRL-7B and Qwen2.5-7B-Instruct, 320 rows each, seed 11.
- Differences between smoke adapters (SFT, ReFT, DPO, GRPO, PPO, 20 steps) and their base on 90 held-out train prompts, rule scorer, were printed in `STATUS_v3.md` (gate G4).
- On 30 Nov, before labelling, Sahil was shown in chat the training reward of both GRPO runs by student turn (first and last 100 steps) and outcome counts of sampled training replies: rule scorer, train problems, instruction P1 only. These were then sealed (`private/sealed/r1`).
- The predictions were written knowing the E4 to E7 pilot, in particular that the withhold vector partly carries warm tone.

## 7. Open before signing

1. The eval set hash (section 3). 2. Sahil's decisions on the 11 near-miss values (section 5, item 2). 3. Whether the * lines stay, the Ud guard on the evaluation set among them.
