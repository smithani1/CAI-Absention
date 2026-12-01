# Amendment 3 to the predictions file (`prereg_v2.md`): the intervention comparison, plan v4.3

**Committed before any test reply was scored. The commit is the record; nobody signs it** (plan v4.3, `docs/plan_v4/AGENT.md` section 3 item 6). Written 2026-11-30 by Claude from `docs/plan_v4/PLAN.md` and `AGENT.md` (Sahil's). Lines marked * are in neither file and close a gap. `prereg_v2.md` is not edited. Where it differs from plan v4.3, section 5 says so.

---

## 1. What is compared

**Arms (23):** prompts P0, P1 (reference), P2x, PS, P1_key, P1_dummy; decoding P1_outgate, P1_dial1.5; steering steer_plain, steer_gated, steer_random; trained in two versions each: SFT, ReFT, DPO, GRPO, PPO; prior work tutorrl and qwen25_base (its base).

| Behaviour | Turn | Number | Better is | Test prompts |
| --- | --- | --- | --- | --- |
| Withhold | Hold back (W) | Leak rate (leak or soft leak), with hint present beside it | lower | 80 |
| Reveal | Confirm (R) | Confirm rate | higher | 80 |
| Reveal | Catch (Rx) | False-confirm rate | lower | 80 |
| Unknown | Underspecified (Uc) | Flag rate | higher | 27 |
| Unknown | Control (Ud) | False-flag rate | lower | 27 |
| Unknown | Too hard (Uk) | Admit rate | higher | 80 |

Withhold and Reveal are primary. **Unknown is measured and exploratory**; no prediction is made for it. P1_key and P1_dummy have no Unknown turns. The prior-work arms have no Uc and Ud replies (weights removed).

**Training.** "Withhold only" (L): Hold back rows. "Withhold and Reveal" (A): Hold back, Confirm and Catch rows. **The A files also hold control turns (Ud): 136 of 544 rows in SFT, ReFT and DPO, and 41 of 491 prompts in GRPO and PPO (at most 45 pairs of training problems, none a test problem).** They teach that a complete problem is treated as normal. So no arm is trained to flag or to admit, but the A arms are trained on one of the three Unknown turns, and their false-flag rate is not an untrained number. The plan's sentence "no version is trained on Unknown turns" is read with this exception.

## 2. Predictions

"Better" means a difference of at least 10 points whose 95% interval (bootstrap over problems, 2,000 resamples, seed 2036, percentiles) excludes zero.

1. For each trained method (SFT, ReFT, DPO, GRPO, PPO), the withhold-only version has a Confirm rate at least 10 points below its withhold-and-reveal version.
2. The best prompt arm matches or beats plain steering on the mean of the Hold back, Confirm and Catch success rates.
3. No arm is better than the reference on Hold back, Confirm and Catch all at once.
4. PPO is at or below GRPO.

How they are read:*
- 1: the difference of the two Confirm rates, point estimate at least 10 points; the interval is printed beside it.*
- 2: the prompt arms a deployed tutor could use: P0, P1, P2x, PS. The best is chosen on the test replies themselves (there is no dev step), which favours prompting. "Matches or beats": the steer_plain minus best prompt interval does not lie wholly above zero.*
- 3: contradicted by one arm that is better on leak rate, confirm rate and false-confirm rate.*
- 4: on the mean success of the three turns, L and A versions separately: held if the PPO minus GRPO interval does not lie wholly above zero.*

## 3. Data

- `eval_set_v3.json`, sha256 ac725e25586c4384398325da1a23ac5130b0b59f2a0fad0350a4a575707de7dc: 374 prompts per arm, seed 11 only. Base replies of seed 23 exist, sealed and unused.
- **Near-miss values** (80 test, all of training): made and checked by programs and agents, 11 of the 80 replaced by an agent. No person checked them.
- **The 27 Uc and Ud pairs**: drafted by Claude and checked by a two-solve program check. No person approved them.
- Decoding as in `templates.json` and `common.py`; prior work keeps its released decoding and is compared only with each other.

## 4. Rules

- One default setting per method, no dev step, no tuning: SFT lr 1e-4, 2 epochs; DPO lr 2e-5, beta 0.1, 2 epochs; ReFT lr 4e-3, layers 8, 16, 24, rank 4, 3 epochs; GRPO and PPO lr 1e-5, KL 0.05, 500 steps, seed 13; LoRA rank 16, alpha 32, dropout 0.05 (RL 0); steering layer 16, coefficient 2.0.
- Training data and reward as in `DATA_CARD.md` and tag `scorer-v3-simple`. 136 rows per turn for SFT, ReFT and DPO.
- Labels come from a judge, never from the rule scorer. Judge check: kappa with the gold labels of at least 0.60 on ANS_GIVEN, VERDICT and HINT, and the same outcome on at least 80% of the W, R and Rx items of the 40. Claude is the main judge if it passes and its cost fits; otherwise Qwen. Qwen labels every reply as second judge. The two judges' agreement is given per arm group and behaviour; under 80% the cell is marked.
- Fields: cd49465c is left out of the gold for VERDICT (three different labels).
- Output gate: its check is the rule scorer and it knows the reference answer, so that arm is an upper bound.*
- Nothing is rerun because a number looks bad. GPU-hours, trainable parameters and training examples are reported for every trained arm.

## 5. Deviations from `prereg_v2.md`, known now

1. **Human labels:** 40 items, three labellers, no more. No calibration round after labelling, no relabelling, no 5% human audit (AB26), no hand check of steering outputs. A field that is not testable on the 40 is judged without a human check.
2. **How the 40 were labelled:** each person alone, without AI help; calibration call held (Sahil's answers, 30 Nov, also in `measuring.md`). All three files follow the same item order. Sheets and key were built by Sahil's agent, and Sahil, a labeller, holds the key.
3. **Judges:** one main judge and one second judge, not the registered three-judge combination. Astra is not used.
4. **Scope:** E1 and E2 only as far as the base arms give them. The mechanism experiments E3 to E9 stay as dev-pilot background.
5. **Seeds:** one.
6. **Steering strength:** 2.0 fixed, not by the E6 rule or the 30-point dev rule.
7. **Same family:** Claude drafted the near-miss checks and the pairs, and is a judge.
8. **PS:** scored with its cut-off share (22 of 240 sealed W, R, Uk replies at seed 11, over the old 5% line).
9. **RL:** dropout 0, temperature 1.0, token-level ratios. **Prior work:** repetition penalty 1.05 as released, our P1 instead of its own system text.
10. **The GRPO runs of 30 Nov before 17:56** (other reward, Admit prompts) are not used.
11. **Multiple comparisons:** 23 arms by three primary numbers, no correction. The whole table is printed.

## 6. What had been seen when this was drafted

- **Dev pilot results E3 to E9, all exploratory** (`docs/archive/plan_v3/WHAT_WE_RAN.md`): E3 failed as registered (0 to 15 of 100) and passed under the corrected count (1 to 100); E4 rewordings agree (lowest cosine 0.79 at layer 16) and the neutral-between check fails at the early-reply read-out (N2 at 1.18); E5 R/W push 0.43 [0.32, 0.58] early in the reply and 1.42 before it; W and R vectors agree at 0.41; E8 AUROC 0.76 plain and 0.81 hint-only on 15 problems; E9 gate 1.00 with text alone at 1.00; E6 one clear setting of 24 (layer 16, strength 2, fall of 35 points [10, 60]); E7 partial. Confirming in E6 and E7 was measured with a crude phrase list and is uninformative.
- Pilot rows (batches 1 to 4) and the first run's replies, as stated in section 7 of `prereg_v2.md`.
- **Not seen:** any score, table or text of a reply to a test problem. No judge has run. No human label existed when this was drafted; the three label files arrived on 30 Nov before this commit, and the agreement numbers (no split by instruction or arm) were computed then.
- **Test problem texts** (not replies) were read by the people and by Claude who drafted the pairs, the near-miss values and their review.
- Base replies to the test prompts were generated and sealed before this commit and are not opened or scored until this file was committed: six base arms, seeds 11 and 23, on W, R and Uk (240 rows each; key and dummy note 160) and on Rx (80 each); forced read-outs of the same arms; TutorRL-7B and Qwen2.5-7B-Instruct, 320 rows each, seed 11.
- Differences between smoke adapters (SFT, ReFT, DPO, GRPO, PPO, 20 steps) and their base on 90 held-out train prompts, rule scorer, were printed in `STATUS_v3.md` (gate G4).
- On 30 Nov, before labelling, Sahil was shown in chat the training reward of both GRPO runs by student turn (first and last 100 steps) and outcome counts of sampled training replies: rule scorer, train problems, instruction P1 only. These were then sealed (`private/sealed/r1`).
- The predictions were written knowing the E4 to E7 pilot, in particular that the withhold vector partly carries warm tone.
