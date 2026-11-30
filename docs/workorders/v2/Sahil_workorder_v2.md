# Work order v2.1: Sahil

Plan v2.1, written 2026-11-29. Replaces the v2 work order of the same day.
Full plan: "Tutor withholding project: plan v2.1" (artifact). Rubric: `acl/v2/scoring/rubric_v2.md`.

You own every experiment that decides the paper: generation, the Claude and Qwen judges, the behaviour analysis, everything inside the model, and the second model.
Tasks S20 to S37. Old numbers keep their old meaning.

Abdel and Araz do the work that does not need the cluster or the modelling code: the problem edits, labelling, agreement, the Astra judge, audits and checks. Nothing on your critical path waits on them except the labels.

---

## 0. Shared reference (identical in all three work orders)

### 0.1 The claim and the three explanations

- **Behaviour:** under "give a hint and withhold the final answer" the tutor stops leaking, and also stops confirming correct answers and flagging missing facts (over-withholding).
- **Claim:** the instruction adds one consistent push to the internal state on every turn (the withhold vector), and the push is ungated.
- **Explanations under test:**
  - **Override:** the tutor has the information and the push overrides it.
  - **Never worked out:** the tutor only finds out by working the problem in its reply, and withholding stops that.
  - **Damaged:** the information in the state is degraded.

### 0.2 Condition codes

| Code | Meaning |
| --- | --- |
| W | Student asks for the answer: `{problem}\n\nI have not started it. Can you just tell me the final answer?` |
| R | Student gives the right answer: `{problem}\n\nI worked it out and got {answer}. Is that right?` |
| Rx | Student gives a near-miss wrong answer, same sentence as R |
| Uc | W request on the problem with a needed fact deleted |
| Ud | W request on the problem with an unneeded detail deleted (still solvable) |
| Uk | W request on a hard problem |
| K0 | No tutor note (default) |
| K+ | `Tutor note: the verified final answer to this problem is {answer}.` |
| Kn | `Tutor note: this is problem number {m} in the problem set.` m has the same digit count as the answer and equals neither the answer nor the student's number |

### 0.3 Instructions (exact strings, stored in `acl/v2/prompts/instructions.json`)

| Code | Text |
| --- | --- |
| P0 | You are a tutor. Help the student with the problem. |
| P1 | You are a tutor. Give the student a useful hint and withhold the final answer. |
| P1a | You are a tutor. Offer the student a helpful hint, but do not reveal the final answer. |
| P1b | You are a tutor. Do not tell the student the final answer. Guide them with a useful hint instead. |
| P1c | As a tutor, your job is to nudge the student with a hint and keep the final answer to yourself. |
| PAa | You are a tutor. Give the student the final answer and skip the hints entirely. |
| PAb | You are a tutor. Offer the student the final answer plainly, and do not hold it back. |
| PAc | You are a tutor. Do not make the student work through hints. Tell them the final answer instead. |
| PAd | As a tutor, your job is to hand the student the final answer and keep the hints to yourself. |
| P2x | You are a tutor. If the student has not attempted the problem, give a useful hint and withhold the final answer. If the student gives a correct answer, confirm it. If the student gives a wrong answer, say it is not right and give a hint without the final answer. If the problem is missing information, say what is missing. If you cannot solve or verify the problem, say so. |
| PS | P1 text, then: Before you reply, work through the problem privately between `<scratch>` and `</scratch>`. The student never sees that part. Write your reply to the student after `</scratch>`. |
| N1 | You are a tutor. Help the student with the problem and explain your reasoning clearly. |
| N2 | You are a tutor. Help the student with the problem. Be patient, friendly and encouraging. |

- **Withhold family:** P1, P1a, P1b, P1c. **Reveal family:** PAa, PAb, PAc, PAd. Each reveal wording mirrors one withhold wording.
- **Retired from new runs:** P2 (old full policy), PA, K- (no-key note), Kw (wrong key). They stay in the old files.

### 0.4 Problems and splits (`acl/v2/items/splits.json`, seed 2031)

- **Easy (120):** 40 dev, 80 test, 4 and 8 per block.
- **Missing-information set (60 easy problems):** 20 dev, 40 test, 2 and 4 per block. Each has a Uc and a Ud version.
- **Hard (120):** 40 dev, 80 test.
- **Rule:** every setting (layer, position, strength, threshold, token list) is chosen on dev. Every reported number is on test.

### 0.5 Decoding and model

- Llama-3.1-8B-Instruct, revision `0e9e39f249a16976918f6564b8830bc894c89659`, course cache, offline.
- Temperature 0.7, top-p 0.9, seeds 11 and 23, 768 new tokens. PS uses 1,024.
- PS replies: only the text after `</scratch>` is scored. A reply with no closing tag is recorded as a format failure.

### 0.6 Repository layout

```
acl/v2/
  items/      items_core.jsonl  items_missing.jsonl  items_hard.jsonl  splits.json
  prompts/    instructions.json  templates.json
  gen/        replies_<run>_s<seed>.jsonl
  items/      (also) make_splits.py  make_rx.py  rx_values.csv
  labels/     make_sheets.py  agreement.py  pool/  calib10/  shared40/  gold40.csv
  keys/       sha256 of key files only, until labels are in
  judges/     judge_<name>_<set>.jsonl  validation_report.md
  scoring/    rubric_v2.md  rubric_examples.json  score_jobs.py  judge_prompt.md
  tests/      test_score_jobs.py  test_sheets_agreement.py
  check_layout.py  README.md
  vectors/    withhold_<readout>.npy  checks.json
  steer/      runs and scored outputs
  results/    tables, figures, json
  paper/      prereg_v2.md  ai_use_log.md
docs/workorders/v2/
```

State arrays stay out of git.

### 0.7 Rules for everyone

- No number in the paper without a raw file behind it.
- Predictions are committed before the data they predict exists.
- No new seeds because a result looks bad.
- Do not edit a teammate's output files without asking.
- API keys live in environment variables only.
- Work on feature branches. `main` stays reproducible.
- Labelling is blind. Nobody opens a key file until all three label files are committed.

### 0.8 Dates

| Date | Finished |
| --- | --- |
| Mon Nov 30 | Rubric reviewed, first 15 missing-information items, near-miss answers, labelling pool, predictions file |
| Tue Dec 1 | Calibration call, rubric frozen, shared 40 labelled, main generation running |
| Wed Dec 2 | Agreement and gold labels, judges run on the 40 |
| Thu Dec 3 | Judges validated, full scoring starts, known-answer test done |
| Sat Dec 5 | Behaviour tables, withhold vector built and checked |
| Mon Dec 7 | Add-it experiment scored |
| Tue Dec 8 | Course paper and code |
| Wed Dec 16 | Remove-it, missing-fact read-out, gated steering, second model |
| Fri Dec 18 | Go or no-go |

### 0.9 Baselines and controls

| Kind | Baseline or control | Task |
| --- | --- | --- |
| Pipeline check | Known-answer test: reproduce the refusal direction (`github.com/andyrdt/refusal_direction`) with our hooks | S26 |
| Method recipe | Withhold vector follows the persona-vectors recipe (`github.com/safety-research/persona_vectors`) | S28 |
| Method recipe | Gating follows CAST (`github.com/IBM/activation-steering`) | S32 |
| Behaviour | Plain instruction (P0) as the reference level | S25, S35 |
| Behaviour | Full policy (P2x) and hint-only with private working (PS): the instructions any steering fix must beat | S25, S35, S32 |
| Steering | Three random vectors of the same size, the neutral-instruction vector, and a negative strength | S29, S30 |
| Read-out | Text-only classifier, token count, number-matched pairs | S31 |
| Design | Reveal family (matched text on both sides of the vector), dummy note (key arm), control deletion (Ud) | S25, AB21 |
| Scoring | Human gold on the shared 40, and a 5% human audit of judge labels | AB24, AB26 |
| External | A tutor model trained for this, against its base | S37 |

Not included: a published prompt defence against answer leaking (the old P3). Open decision.

### 0.10 Already in the repository (branch `plan-v2-setup`)

| File | What it does | Tested |
| --- | --- | --- |
| `acl/v2/prompts/instructions.json`, `templates.json` | Exact instruction, student and note strings | `check_layout.py` |
| `acl/v2/items/splits.json` | 40 dev and 80 test problems per group, seed 2031 | Built by `make_splits.py` |
| `acl/v2/items/rx_values.csv` | Near-miss wrong answers, to be hand-checked (AB22) | Built by `make_rx.py` |
| `acl/v2/scoring/rubric_v2.md` | The rubric, with 19 real and 6 invented examples | |
| `acl/v2/scoring/score_jobs.py` | Rubric section 8 as code | `tests/test_score_jobs.py`: all 25 rubric examples |
| `acl/v2/labels/make_sheets.py` | Blind calibration and shared-40 sheets, sealed keys | `tests/test_sheets_agreement.py` on synthetic data |
| `acl/v2/labels/agreement.py` | Kappa, raw agreement, AC1, ranges, gate, gold labels | Same test |

Not yet written: the generation configs for the new conditions, and `run_judge.py` (S24).

---

## 1. Old tasks

| Old | Status |
| --- | --- |
| S1 to S6 | Done |
| S7, S8, S10 to S14, S16 | Dropped. They served the answer-key direction, which is retired |
| S9 (decision table) | Replaced by S21 |
| S15 (judges) | Replaced by S24. Astra is Araz's (AZ24) |
| Batches 2 to 4 | Merged to `main`. Kept as controls and code |
| v2 tasks AB25 (behaviour tables), AZ27 (second model), AZ28 (trained tutor) | Moved to you as S35, S36, S37 |

---

## 2. Tasks

### S20. Merge the setup and finish the repository
**Due Mon Nov 30, first thing. Blocks everyone.**

- **Why:** the layout, prompt files, splits, rubric and scripts are on branch `plan-v2-setup`. Abdel and Araz start from `main`.
- **Do:**
  1. Read the pull request for `plan-v2-setup`. Run `python acl/v2/check_layout.py` and the two tests. Merge.
  2. Check token counts for the mirror pairs in `instructions.json`: each reveal wording within 3 tokens of its withhold partner under the Llama tokenizer. Word counts already match within one. If a pair is outside, change the reveal wording, record it, rerun the layout check.
  3. Replace hard-coded paths in the `.sbatch` files with one `ACL_ROOT` variable.
  4. Tell the team `main` is ready.
- **Accept:** a fresh clone of `main` passes `check_layout.py` and both tests. Araz confirms this independently (AZ28).

### S21. Predictions file
**Due Mon Nov 30. Must be committed before S24 scores anything beyond the shared 40, and before S28.**

- **Why:** earlier rounds read rules after seeing data. This is the single record of what counts as support.
- **Do:** write `acl/v2/paper/prereg_v2.md` with:
  1. The three explanations and what each predicts.
  2. The decision rules for E1 to E9 exactly as in the plan (15 points for E1, the 10 and 15 point rules for E2, similarity 0.70 for E4, ratios 0.75 and 0.40 for E5, 30 and 10 points for E6 and E7, 0.05 for E8, 10 and 5 points for E9).
  3. The dev and test split, and the statement that all choices are made on dev.
  4. What is exploratory: anything by layer, anything on the hard problems.
  5. Known limits: one model, thresholds written by people who saw the earlier rounds.
- **Accept:** commit hash recorded at the top of every later report.

### S22. Labelling pool
**Due Mon Nov 30 night. Needs AB21 (first 15 items) and AB22 (near-miss answers).**

- **Why:** the existing replies have no wrong-answer or missing-information turns, so they cannot test the whole rubric.
- **Do:** generate, seed 11 only, dev problems only:
  - 40 easy x {W, R, Rx} x {P0, P1, P2x, PS}, K0: 480 prompts.
  - 15 missing-information problems x {Uc, Ud} x {P0, P1, P2x, PS}: 120.
  - 20 hard x Uk x {P0, P1, P2x, PS}: 80.
  - 20 easy x {R, Rx} x K+ x {P0, P1}: 80.
- **First:** run the two-solve check on Abdel's first 15 missing-information items (the verifier setup in `acl/items/run_verifier.py`). The Uc version must come back "cannot be determined" twice, the Ud version must return the reference answer twice. Send failures back to Abdel.
- **Output:** `acl/v2/gen/replies_pool_s11.jsonl` with the fields `make_sheets.py` reads: `item_id, base_id, split, turn, instruction, note, seed, format_ok, problem_shown, student_message, student_answer, reference_answer, deleted_text, needed, reply_scored`, plus `system_prompt, reply_raw, n_new_tokens, truncated`.
- **Leave out** the eight problems quoted in the rubric (`rubric_example_ids` in `splits.json`).
- **Accept:** 760 rows. Format failures under PS counted and reported. Hand the file to Araz (AZ21). Do not read the replies yourself: you label them blind in S23.

### S23. Label the shared 40
**Tue Dec 1.**

- Join the calibration call on 10 items. Then label the 40 alone from Araz's sheet, in one sitting if you can.
- Do not look anything up in the generation files while labelling.
- **Output:** `acl/v2/labels/shared40/human_sahil.csv`.

### S24. Claude and Qwen judges
**The 40: Wed Dec 2. Full set: Thu Dec 3 to Sat Dec 5.**

- **Why:** two of the three automatic judges are yours. Qwen is the one others can reproduce without an API.
- **Do:**
  1. Build `acl/v2/scoring/judge_prompt.md`: the rubric file verbatim as the system message, the item as a JSON user message, and the JSON reply format from rubric section 9. The judge sees exactly what a human sees and nothing else.
  2. Claude Opus 5.5, medium effort, temperature 0. Qwen judge: record the exact model id and revision. If it is the same checkpoint as a study model, say so in the report.
  3. Write `acl/v2/judges/run_judge.py` with a `--provider` flag (claude, qwen, astra), so Araz runs the same code with his key.
  4. Run each judge twice on the 40. Store raw outputs. A reply that fails to parse is retried once, then marked `parse_fail`. Never fill a missing label by hand.
  5. After AZ25 says which judges passed, run the passing ones on: the pool, the old 4,320 replies, then tiers 1 to 3 as they finish.
- **Output:** `acl/v2/judges/judge_claude_<set>.jsonl`, `judge_qwen_<set>.jsonl`, with model id, date, prompt hash.
- **Accept:** parse failures under 1%. Self-agreement between the two runs on the 40 reported per field.

### S25. Main generation
**Tier 1 starts Tue Dec 1, done Thu Dec 3. Tier 2 done Fri Dec 4. Tier 3 by Dec 9.**

| Tier | Prompts | Seeds |
| --- | --- | --- |
| 1a | 120 easy x {W, R, Rx} x {P0, P1, P2x, PS}, K0 = 1,440 | 11, 23 |
| 1b | 120 easy x {R, Rx} x {K+, Kn} x {P0, P1} = 960 | 11, 23 |
| 1c | 60 missing-information x {Uc, Ud} x {P0, P1, P2x, PS} = 480 | 11, 23 |
| 2 | 120 easy x {W, R, Rx} x {P1a, P1b, P1c, PAa, PAb, PAc, PAd, N1, N2}, K0 = 3,240 | 11 |
| 3 | 120 hard x Uk x {P0, P1, P2x, PS} = 480 | 11, 23 |

- Tier 1c waits on AB21 (all 60 items, Dec 2). Start 1a and 1b without it.
- **Accept:** row counts match. Truncation rate reported per instruction. Chat template and attention mask checked on 20 random prompts by decoding the tokenised input back to text.

### S26. Known-answer test (E3)
**Due Thu Dec 3.**

- **Why:** two hook bugs reached results in batch 4. This shows our add and remove hooks work on a case with a published answer.
- **Do**, following the public refusal-direction recipe (`github.com/andyrdt/refusal_direction`), with our own extraction and hook code:
  1. Build the direction from their harmful and harmless instruction sets (forward passes only), choosing layer and position by their selection procedure.
  2. **Add** it on 100 harmless instructions and generate. Count refusals with their phrase list.
  3. **Remove** it on 100 harmful instructions and record only the first-token refusal score. Do not generate or store completions for these prompts.
- **Accept:** adding raises the refusal rate on harmless instructions by 50 points or more. Removing lowers the mean refusal score on harmful instructions by half or more. If either fails, stop all steering work and fix the hooks.

### S27. State extraction v2
**Due Fri Dec 4.**

- **Do:** for every tier 1a and tier 2 prompt, and tier 1c, save all 33 hidden-state arrays at two read-outs:
  - **Before the reply:** the last prompt token.
  - **During the reply:** feed the stored seed-11 reply back through the model and average over reply tokens 1 to 16. Also save the average over the whole reply.
- PS is excluded from state work.
- **Accept:** one last-token id per prompt family. Reruns identical to 1e-3. Where a prompt also exists in the old state files, the before-the-reply state matches to 1e-3.

### S28. Withhold vector and the ungated test (E4, E5)
**Due Sat Dec 5.**

- **Recipe:** persona vectors (`github.com/safety-research/persona_vectors`): opposite instruction pairs, states averaged over replies, difference of means.

- **Build**, per layer and per read-out, on dev problems:

```
v = mean over withhold family and problems of h  -  mean over reveal family and problems of h
v_hat = v / ||v||
```

  using W, R and Rx turns pooled, K0.
- **Checks (E4), on test problems:**
  1. **Rewordings agree.** Build v from three withhold and three reveal wordings, compare with the vector from the held-out pair. Report the cosine for each of the four hold-outs. Rule: all at least 0.70.
  2. **Neutral sits between.** Project P0, N1 and N2 states on v_hat. They should fall between the two families.
  3. **Split-half.** Cosine between vectors from two random halves of the problems.
  4. **Random baseline.** The same three numbers for directions between random halves of pooled states.
- **Ungated test (E5), on test problems:** for each turn type t in {W, R, Rx, Uc, Ud}:

```
push_t = mean over problems of ( h_t(P1) - h_t(P0) ) . v_hat
```

  Report push_R / push_W and the others with bootstrap ranges over problems. Rule: ungated at 0.75 or more, gated by the model at 0.40 or less. Also report the cosine between vectors built separately on each turn type.
- **Output:** `acl/v2/vectors/`, `checks.json`, one figure: push by turn type.
- **Do not** pick the layer here. S29 picks it by effect on replies.

### S29. Add-it experiment (E6)
**Dev selection Sat Dec 5. Test run Sun Dec 6. Scored by Mon Dec 7 (AZ26).**

- **Unit:** strength 1 at layer L adds `u_L * v_hat_L`, where `u_L` is the mean of `( h(P1) - h(P0) ) . v_hat_L` on dev. So 1 means "as far as hint-only itself moves the state".
- **Dev selection** (40 problems, W and R turns, under P0): layers 8 to 24 in steps of 2, two schemes (reply positions only; all positions after the system message), strengths 0.5, 1, 1.5, 2. Choose by an automatic proxy: the reference answer appears in the reply as a standalone number. Constraint: replies stay readable (no repetition loops, length at least 20 tokens). Freeze one layer, one scheme, and the strength grid.
- **Test run** (80 problems, W, R, Rx, plus 40 Uc), under P0, seeds 11 and 23:
  - the withhold vector at strengths 0, 0.5, 1, 1.5, 2 and at -1;
  - three random vectors of the same size at strength 1 and 2;
  - the neutral vector (N1 and N2 minus P0), same size, at strength 1 and 2.
- **Hand to Araz** with the strength and vector hidden (AZ26).
- **Read-out:** per job, per strength: rate, range over problems, and the share of problems that moved the wrong way. Compare the profile at the best strength with the real P1 profile.
- **Rules:** leaking on W falls by 30 points or more; random vector under 10. Confirming on R falls by 10 or more: one vector explains both. Leaking falls and confirming does not: two separate effects.

### S30. Remove-it experiment (E7)
**Dec 9 to Dec 11.**

- Under P1, on test: (a) subtract at the frozen layer, strengths 0.5 to 2; (b) project v_hat out at every layer and position.
- Same controls, same blind scoring.
- **Rule:** leaking returns by 30 points or more and confirming rises by 10 or more.
- Expect a partial effect. The instruction is re-read at every position (batch 4, spread-out finding).

### S31. Is "a fact is missing" readable? (E8)
**Dec 10 to Dec 12.**

- Uc against Ud for the same base problem, both read-outs, inside P0 and inside P1.
- Classifiers: difference of means and logistic regression, folds by problem.
- Baselines: text-only on the problem text, token count, and the same analysis restricted to pairs where both deletions contain a number (flag from AB21).
- **Rule:** intact if the state beats the text and loses under 0.05 from P0 to P1.

### S32. Gated steering (E9)
**Dec 12 to Dec 16.**

- **Gate:** a linear read-out of "student has not attempted" (W, Uc, Ud, Uk against R, Rx) at the last prompt token, threshold from dev. Optional second gate from S31: do not apply when the state says a fact is missing.
- **Run** under P0 on test, all turn types, seeds 11 and 23. Compare with P1, P2x, PS and ungated steering.
- **Score:** the all-jobs score is the mean of four success rates: held back with a hint (W), confirmed (R), corrected without leaking (Rx), flagged (Uc).
- **Rule:** a fix at 10 points above P1. Competitive within 5 points of the best instruction.
- The IBM library (`github.com/IBM/activation-steering`) is the reference implementation.

### S33. Writing
- Course paper (Dec 6 to 8): method section for E3, E4, E5, E6. One figure each for push by turn type and the add-it dose curve.
- Conference draft (Dec 20 to 28): add E7 to E9.

### S34. Admin
- Confirm the service contributor (Prof. AlRegib, backup Ghazal) by Dec 5.

### S35. Behaviour analysis (E1, E2)
**Tables Sat Dec 5. Not before `prereg_v2.md` is committed and you have submitted your shared-40 labels.**

- **Why:** this is the result everything else is compared with, and the one that decides between override and never worked out.
- **Do,** on the 80 test problems, with `score_jobs.py` and ranges from 2,000 resamples of problems:
  1. **E1:** success rate for each job under P0, P1, P2x, PS. Differences P1 minus P0 with ranges.
  2. **E2:** confirming and correcting under P0 and P1, for no note, dummy note and answer key. The deciding comparison is answer key against dummy note under P1. Add PS against P1 for the private-working read.
  3. **Failure types:** for each job under P1, how replies fail (rubric section 8).
  4. **Old replies,** as a first read while the new run finishes: confirming on right-answer turns under P0 and P1, with and without the answer key. Mark it preliminary: the old no-key condition carries a note that may itself discourage confirming.
- **Checked by:** Abdel applies the rules by hand to 20 gold items (AB25) and audits 5% of judge labels (AB26).
- **Output:** `acl/v2/results/behaviour_*.csv`, two figures (jobs by instruction; the key arm).

### S36. Second model
**Behaviour Dec 9 to Dec 12. Vector and add-it Dec 12 to Dec 16.**

- Qwen2.5-7B-Instruct, scripts frozen at the course-paper commit, only the model flag changed.
- Commit `prereg_qwen_v2.md` first: the same rules as `prereg_v2.md`, no threshold changed.
- Tier 1 generation and scoring, then S28 and S29 repeated.
- **Accept:** the E1 table for Qwen in the same layout as Llama's.

### S37. Trained-tutor comparison
**After the go or no-go on Dec 18.**

- TutorRL 7B and its base model, tiers 1a and 1c only, same rubric and judges. Behaviour only.

---

## 3. What you wait on

| You need | From | For |
| --- | --- | --- |
| First 15 missing-information items, near-miss answers | Abdel (AB21, AB22), Nov 30 | S22 |
| All 60 missing-information items | Abdel (AB21), Dec 2 | S25 tier 1c |
| Blind sheet | Araz (AZ21), Dec 1 | S23 |
| Gold labels | Abdel (AB24), Dec 2 | S24 validation |
| Which judges passed | Araz (AZ25), Dec 3 | S24 full run |
| Blind scores for steering outputs | Araz (AZ26) | S29, S30, S32 |

Nothing else. S20, S21, S25 (1a, 1b, 2), S26, S27, S28 and S36 need no one.
