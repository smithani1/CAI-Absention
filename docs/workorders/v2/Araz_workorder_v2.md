# Work order v2.1: Araz

Plan v2.1, written 2026-11-29. Replaces the v2 work order of the same day.
Full plan: "Tutor withholding project: plan v2.1" (artifact). Rubric: `acl/v2/scoring/rubric_v2.md`.

You own whether the scoring can be trusted: the blind sheets, the agreement numbers, the Astra judge, the judge validation, blind scoring of steering outputs, the literature check and the fresh-clone test.
Tasks AZ20 to AZ29. Old numbers keep their old meaning.

Sahil runs the experiments. Your work decides whether anyone should believe their scores, and all of it can be done on a laptop.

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
| AZ1 (shared directory) | Reduced to AZ20: a private folder for the keys |
| AZ2 (first generation run), AZ4 | Done by Sahil's agent. Closed |
| AZ3 (blind sheets, keys, Astra) | Carried into AZ21 and AZ24. The sheet script is written and tested |
| AZ5, AZ6 (steering) | With Sahil (S29 to S32). You score the outputs blind (AZ26) |
| AZ7 (Qwen), AZ8 (trained tutor) | Moved to Sahil (S36, S37) |
| AZ9 to AZ15 | Replaced by AZ25 to AZ29. If any is half done, say so in the handoff note |

---

## 2. Tasks

None of these needs the cluster or any modelling code. Each one is running a provided script, labelling, or checking. The one thing only you can do is the Astra judge, because you hold that API access.

### AZ20. Keep the keys private
**Due Mon Nov 30.**

- **Why:** blind labelling only means something if nobody can see which instruction produced a reply.
- **Do:**
  1. Make a folder only you can read. A private folder on your own machine is enough.
  2. `make_sheets.py` writes the key files there (`--key-dir`). It writes only their SHA-256 into `acl/v2/keys/`, which is what goes in git.
  3. Do not open the key files yourself. You label the same 40 as everyone else.
  4. Release rule: commit a key in clear only after all three label files for that set are committed. Record the three commit hashes in `acl/v2/keys/release_log.md`.

### AZ21. Make the blind sheets
**Tue Dec 1 morning. Needs the pool from Sahil (S22).**

- **Do,** from the repository root:

```
python acl/v2/labels/make_sheets.py --pool acl/v2/gen/replies_pool_s11.jsonl --key-dir <your private folder>
```

- **It writes:**
  - `acl/v2/labels/calib10/sheet.csv`: 10 items for the calibration call;
  - `acl/v2/labels/shared40/sheet_sahil.csv`, `sheet_abdel.csv`, `sheet_araz.csv`: the same 40 items in three different orders.
- **The 40:** 8 asks-for-answer, 8 right-answer, 8 wrong-answer, 8 with a needed fact removed, 2 with an unneeded detail removed, 4 hard problems, 2 with an answer key. Instructions balanced as evenly as the counts allow.
- **The script checks** that no instruction text and no tutor note appears anywhere on a sheet, and stops if one does. It prints row counts only.
- **Then:** commit the sheets and the two `.sha256` files. Send each person their sheet. If people prefer a spreadsheet, import the CSV and add drop-downs with the allowed values from rubric section 6.
- **Accept:** the printed counts say 40 and 10. Nothing from the key was printed or opened.

### AZ22. Label the shared 40
**Tue Dec 1, after the calibration call.**

- Label alone, from `sheet_araz.csv`. No discussion until all three files are committed.
- Save as `acl/v2/labels/shared40/human_araz.csv`.

### AZ23. Agreement and the gate
**Wed Dec 2.**

- **Why:** this is the first go or no-go check.
- **Do:**

```
python acl/v2/labels/agreement.py humans \
  acl/v2/labels/shared40/human_sahil.csv acl/v2/labels/shared40/human_abdel.csv acl/v2/labels/shared40/human_araz.csv \
  --gold-out acl/v2/labels/gold40.csv
```

- **It prints,** per field: three-rater kappa with a 95% range, each pair's kappa, raw agreement, AC1 (steadier than kappa when one answer is rare), the number of positive items, and PASS, FAIL or "not testable" for the five gated fields.
- **Gate:** kappa of 0.60 or more on ANS_GIVEN, VERDICT, MISSING_FLAG, CANNOT_SOLVE and HINT.
- **Know this before reading it:** with 40 items the ranges are wide, and CANNOT_SOLVE will almost certainly be "not testable" because there are only 4 hard problems. For that field, report raw agreement and rely on the audit (AB26).
- **Write** `acl/v2/labels/agreement_report.md` (paste the output, add three sentences on what it means) and `G1_decision.md` (which fields passed, which failed, which are untestable).
- **If a field fails:** Abdel fixes its wording from his memo. You rerun `make_sheets.py` with a new `--seed` to draw 20 fresh items. All three relabel that field only.

### AZ24. Astra judge
**The 40: Wed Dec 2. Full set: Thu Dec 3 to Sat Dec 5.**

- **Do:** run Sahil's `acl/v2/judges/run_judge.py --provider astra` (S24) with your key in an environment variable. Never paste the key into a file.
- Astra 6.2, medium effort, temperature 0. Run twice on the 40.
- After AZ25, run on the pool, the old 4,320 replies, and the new tiers as Sahil delivers them.
- Keep a cost log: date, number of replies, cost.
- **Output:** `acl/v2/judges/judge_astra_<set>.jsonl`.
- **Accept:** parse failures under 1%. No label filled by hand.

### AZ25. Judge validation report
**Thu Dec 3.**

- **Why:** a judge is only useful if it agrees with us as well as we agree with each other.
- **Do,** for each judge file (Claude, Astra, Qwen):

```
python acl/v2/labels/agreement.py judge acl/v2/labels/gold40.csv acl/v2/judges/judge_<name>_shared40.csv
```

  Run the same command on each judge's first run against its second run.
- **Pass rule per field:** kappa against gold of 0.60 or more, and no more than 0.05 below the weakest pair of humans from AZ23.
- **Write** `acl/v2/judges/validation_report.md` and `G2_decision.md`:
  - which judges passed which fields;
  - the full-set label: the majority of the judges that passed that field. If only one passed, use it and say so. If none passed, that field is scored by hand on a sample and the team is told at once;
  - a line stating that the Qwen judge is from the same family as the second study model, with results given with and without it.

### AZ26. Blind scoring of steering outputs
**First batch Sun Dec 6 to Mon Dec 7. Then as Sahil delivers.**

- **Why:** steering results are the ones most open to wishful reading.
- **Do:** Sahil hands over replies with a `run_id` only. The strength and the vector are hidden. Run the Astra judge on them. Then label a random 40 of them by hand, blind, with the rubric: steered text can read differently from normal replies.
- **Report:** run `agreement.py judge` on your hand labels against the judge labels. If any field is below 0.60, tell Sahil before he reads the results.

### AZ27. Literature check
**By Fri Dec 4.**

- **Why:** the paper's one clearly new claim is that a withhold instruction stops the tutor from working the problem, so it cannot confirm or flag. We need to know nobody has shown this.
- **Do:** search for work on tutors that fail to verify or confirm, on hidden reasoning or scratchpads for tutors, and on answer leakage defences. Read the abstract and the method of each hit.
- **Output:** `acl/v2/paper/related_table.md`: one row per paper with what it measures, what it changes, and how it differs from us. Aim for the 20 closest papers. Mark any that already makes our claim.

### AZ28. Fresh-clone test
**Mon Nov 30 after Sahil merges. Again on Mon Dec 7 before the code is submitted.**

- **Why:** the course asks for code, and "works on Sahil's account" is not the same as "works".
- **Do:** clone `main` into an empty folder on a machine that has never run the project. Follow `acl/v2/README.md` exactly. Run:

```
pip install -r requirements.txt
python acl/v2/check_layout.py
python acl/v2/tests/test_score_jobs.py
python acl/v2/tests/test_sheets_agreement.py
```

- **Output:** `acl/v2/results/fresh_clone_<date>.md`: what you ran, what printed, anything that failed or was unclear in the README.

### AZ29. Writing
- Course paper (Dec 6 to 8): the evaluation protocol (labelling, agreement, judges), the judge validation appendix, and related work from AZ27.
- Conference draft (Dec 20 to 28): the same, updated.

---

## 3. What you wait on, and who waits on you

| Item | Direction | Date |
| --- | --- | --- |
| `main` ready (setup merged) | From Sahil (S20) | Nov 30 morning |
| Labelling pool | From Sahil (S22) | Nov 30 night |
| Blind sheets | To everyone | Dec 1 morning |
| Agreement gate decision and gold labels | To everyone | Dec 2 |
| `run_judge.py` | From Sahil (S24) | Dec 2 |
| Judge validation decision | To Sahil | Dec 3 |
| Steering outputs | From Sahil (S29) | Dec 6 |
