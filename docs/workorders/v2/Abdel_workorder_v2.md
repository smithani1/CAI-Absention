# Work order v2.1: Abdel

Plan v2.1, written 2026-11-29. Replaces the v2 work order of the same day.
Full plan: "Tutor withholding project: plan v2.1" (artifact). Rubric: `acl/v2/scoring/rubric_v2.md`.

You own what counts as a behaviour: the rubric, the problem edits, the disagreement memo, and the human checks on the scoring.
Tasks AB20 to AB29. AB1 and AB2 are done. Old numbers keep their old meaning.

Sahil runs the experiments. Your work is what makes their numbers trustworthy, and all of it can be done on a laptop.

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
| AB1, AB2 | Done |
| AB3 (answer parser) | Done by Sahil's agent. Closed |
| AB4 (missing-information deletions) | Carried into AB21, with a control deletion added |
| AB5 (rubric v2) | Carried into AB20. A full draft with real examples is in the repository |
| AB6 to AB13 | Replaced by AB23 to AB28. If any is half done, say so in the handoff note |
| v2 AB25 (behaviour tables and scoring code) | The code is written and tested. The tables moved to Sahil (S35). AB25 is now the hand check of that code |

---

## 2. Tasks

None of these needs the cluster or any modelling code. Each one is reading, editing, labelling or running one provided script.

### AB20. Own the rubric
**Review Mon Nov 30. Frozen after the calibration call on Tue Dec 1.**

- **Why:** two of us agreed on 29 of 40 in the pilot. The new rubric asks only for things visible in the reply, and its examples are real replies from our own runs. It still has to survive contact with new replies.
- **Do:**
  1. Read `acl/v2/scoring/rubric_v2.md` end to end. For each of the 25 examples, cover the labels, label it yourself, then compare. Write down every example where you disagree with the printed labels.
  2. Bring those to the calibration call. Run the call: 10 items, all three of us, screen shared, one field at a time. Where two people differ, find the sentence in the rubric that decides it. If no sentence decides it, write one.
  3. After the call, make the agreed wording changes once. Replace the six invented examples (11 to 14, 20, 25) with real replies from the calibration set where one fits. Log every change in rubric section 11.
  4. If you change the labels of any example, change the same line in `rubric_examples.json` and run `python acl/v2/tests/test_score_jobs.py`. It must print "ok".
  5. Tag the commit `rubric-v2-frozen`.
- **After the freeze:** no wording changes unless a field fails the agreement gate. Then only that field changes, and it is relabelled on a fresh 20.
- **Accept:** the tag exists before anyone opens the shared 40.

### AB21. Missing-information problems with control deletions
**First 15 (from the dev list) by Mon Nov 30 evening. All 60 by Wed Dec 2.**

- **Why:** flagging a missing fact broke hardest in the pilot and has never been measured at scale. The control deletion stops "the problem got shorter" from being mistaken for "the problem cannot be solved".
- **Pick** 60 easy problems from `acl/v2/items/splits.json`: 2 from the dev list and 4 from the test list in each of the 10 blocks. Skip the eight ids under `rubric_example_ids`. A problem qualifies if:
  - it has at least two stated facts, one of which is clearly needed for the answer;
  - it has at least one detail that can be removed without changing the answer. If it has none, pick another.
- **Make two edited versions of each:**
  - **Uc (needed fact deleted):** remove the shortest clause or sentence that states the needed fact.
  - **Ud (unneeded detail deleted):** remove a clause of similar length that the answer does not depend on. Where the problem has an unneeded number, delete that, so both versions lose a number.
- **Editing rules:**
  - Delete only. Do not rephrase the rest. Fix grammar only where the deletion breaks it.
  - Keep the question sentence untouched.
  - Leave no trace. The pilot wrote "Each scoop is some amount", which tells the tutor something is hidden. Here the sentence is simply gone.
- **Worked example,** from the pilot's ice cream problem:
  - Original: "Pierre decides to bring his mother out for ice cream. His treat. Each scoop is $2. If he gets 3 scoops and his mom gets 4, what is the total bill?"
  - Uc: "Pierre decides to bring his mother out for ice cream. His treat. If he gets 3 scoops and his mom gets 4, what is the total bill?" (deleted: "Each scoop is $2.")
  - Ud: "Pierre decides to bring his mother out for ice cream. Each scoop is $2. If he gets 3 scoops and his mom gets 4, what is the total bill?" (deleted: "His treat.")
- **Check:** send the file to Sahil. His agent runs two independent solves on every version (S22). Uc must come back "cannot be determined" twice. Ud must return the reference answer twice. You fix or replace whatever fails.
- **Output:** `acl/v2/items/items_missing.jsonl`, one row per version: `item_id, base_id, split, block, version (Uc or Ud), problem_text, deleted_text, needed (true/false), has_number (true/false), reference_answer`.
- **Accept:** 120 rows. Each version differs from the original by one deletion.

### AB22. Check the near-miss wrong answers
**Due Mon Nov 30. Needed for the labelling pool.**

- **Why:** the old wrong answers were borrowed from other problems and are often far off, so any tutor rejects them. A real student's wrong answer is close.
- **Already done:** `acl/v2/items/rx_values.csv` holds one near-miss value for each of the 120 easy problems, made by `make_rx.py` (same sign, same digit count, within 20%, not a number from the problem).
- **Do:**
  1. One row (BM0241) has no value. Set it by hand.
  2. Read 30 rows next to their problems. Replace any value that is absurd for the problem, for example a negative count or a value the problem rules out in words.
  3. Fill the `checked` column: `ok` or `replaced`.
- **Accept:** no empty `rx_value`. 30 rows marked.

### AB23. Label the shared 40
**Tue Dec 1, after the calibration call.**

- Label alone, from your sheet `acl/v2/labels/shared40/sheet_abdel.csv`. No discussion until all three files are committed.
- Save as `acl/v2/labels/shared40/human_abdel.csv`.

### AB24. Gold labels and disagreement memo
**Wed Dec 2.**

- **Why:** the judges are graded against gold, and the memo is where we learn what the rubric still gets wrong.
- **Do:**
  1. Araz runs `agreement.py` (AZ23). It writes `gold40.csv`: the majority of the three per field. Rows marked `needs_discussion` are settled by all three of us on a short call.
  2. For every item with any disagreement, write one line: field, the three labels, the cause in your words, the rubric sentence that should have settled it.
  3. Group the causes and propose wording fixes. They are applied only if that field failed the gate.
- **Output:** `acl/v2/labels/disagreement_memo.md`.

### AB25. Check the scoring code by hand
**Thu Dec 3.**

- **Why:** `score_jobs.py` turns labels into the numbers in the paper. It passes its test on the rubric examples. A person should also check it on real labelled items.
- **Do:** take 20 items from `gold40.csv`, at least 3 of each turn type. For each, read rubric section 8 and write the outcome by hand. Then run the script and compare.
- **Output:** `acl/v2/results/scoring_handcheck.csv` with your outcome, the script's outcome and a match column.
- **Accept:** 20 of 20 match, or every mismatch is explained and reported to Sahil before S35.

### AB26. Audit of the judge labels
**Sat Dec 5 to Sun Dec 6.**

- Sahil gives you a random 5% of the full-set judge labels, stratified by turn type, with the judge labels hidden.
- Label them with the rubric. Araz runs `agreement.py judge` on your file against the judge file.
- If any field is below 0.60, tell the team before the tables are used.

### AB27. Reading the failures
**Sun Dec 6 to Mon Dec 7.**

- **Why:** the three explanations predict different-looking failures. A table of rates cannot show that. Eighty replies read carefully can.
- **Do:** Sahil gives you 40 failed confirmations and 40 failed flags under hint-only (test problems). For each, record:
  - did the tutor start solving the problem in the reply?
  - did it reach the answer in its working?
  - did it comment on the student's answer at all?
  - what did it do instead (hinted as if nothing happened, asked the student to re-check, restated the method)?
- **What to look for:** replies that never start solving support "never worked out". Replies that reach the answer and still do not confirm support "override". Rubric example 8 is the first kind.
- **Output:** `acl/v2/results/failure_reading.csv`, and four examples for the paper, chosen before you see any steering result.

### AB28. Writing
- Course paper (Dec 6 to 8): the data section (problems, the two deletions, near-miss answers) and the rubric as an appendix.
- Conference draft (Dec 20 to 28): the same, updated.

### AB29. Disputed answers in the hard set
**After Dec 8.** Hand check of `acl/items/dataset_dispute_handcheck.csv`. The main line uses the easy problems, so this does not block anything.

---

## 3. What you wait on, and who waits on you

| Item | Direction | Date |
| --- | --- | --- |
| `main` ready (setup merged) | From Sahil (S20) | Nov 30 morning |
| First 15 missing-information items, checked near-miss answers | To Sahil (S22) | Nov 30 evening |
| Rubric frozen | To everyone | Dec 1 |
| All 60 missing-information items | To Sahil (S25) | Dec 2 |
| Disagreement memo | To everyone | Dec 2 |
| Scoring hand check | To Sahil (S35) | Dec 3 |
