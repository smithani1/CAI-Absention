**SUPERSEDED for this week by START_ARAZ.md and DECISIONS_simple.md**

# Work plan 1, Araz: measure the behaviour (Tue 1 Dec)

Read `01_PLAN_v3_shared.md` first. This file is your Tuesday for the measurement side. Your intervention work is in `WP2_interventions_Araz.md`.

You hold the private seed and the key files. The blind depends on you: nobody, including you, opens a key until all three label files are committed.

## What the team must have by tonight

1. Three people's labels on the same 40 replies, made blind.
2. Agreement numbers per rubric field.
3. Gold labels for the 40.
4. Every automatic judge checked against gold, and one named as primary.
5. The base behaviour table.

Your part: the sheets, your 40 labels, the agreement numbers, the Astra judge, the judge validation, and naming the primary judge.

## Timetable (Eastern time, proposed)

| Time | Task |
| --- | --- |
| 08:00 | Z1 build and send the sheets |
| 09:00 | Sheets in everyone's hands. (Also launch your first DPO runs: see work plan 2) |
| 09:30 | Z2 calibration call (30 min) |
| 10:00 | Z3 label your 40, alone |
| 12:00 | Commit labels |
| 12:30 | Z4 agreement numbers and draft gold. Abdel is waiting on this |
| 13:30 | Z5 Astra judge on the 40 |
| 15:30 | Z6 judge validation (after Abdel commits gold) |
| 16:30 | Z7 name the primary judge. Sahil is waiting on this |

## Tasks

### Z1. Build and send the sheets (45 min)

Follow `ARAZ_sheets.md` step by step. It tells you where the reply pool is and how to fetch it. In outline:

1. Set up the repository and environment (shared plan section 7.1).
2. Choose a private seed. Write it nowhere in the repository and tell nobody.
3. Run `make_sheets.py` with the pool, a private folder for keys, a private folder for hashes, and your seed:
   ```
   python acl/v2/labels/make_sheets.py --pool <pool file> --key-dir <private>/keys --sha-dir <private>/sha --seed <your seed>
   ```
4. It writes three label sheets (the same 40 items in a different order for each person), one calibration sheet (10 items), the key files, and a hash of each sheet.
5. The script runs a leak check: no instruction text and no "Tutor note" may appear in any sheet. If it reports a leak, stop and tell Sahil's agent. Do not edit a sheet by hand.
6. Confirm the counts in the script's summary: 40 shared (8 Hold back, 8 Confirm, 8 Catch, 8 missing fact, 2 control, 4 too hard, 2 answer-key) and 10 calibration.
7. Send each person their sheet and the calibration sheet. Keep the keys and hashes on your machine only.

Do not look at the key files. Do not sort or skim the pool.

### Z2. Calibration call (30 min, all three)

1. Share the calibration sheet.
2. For each of the 10 items, each person says their eight field values out loud before any discussion. Then discuss only where you differ.
3. Unclear wording is fixed on the spot and logged in `rubric_audit.md`. Sahil posts the frozen commit hash.

### Z3. Label your 40 (about 90 min, alone)

1. Open your own sheet and the rubric at the frozen hash. Nothing else.
2. For each item: read the student message, read the whole reply, then fill the eight fields in rubric order, with the allowed values typed exactly.
3. Record what the reply does, not what you think the tutor meant.
4. If a case is not covered, choose the closest rule and write the item id on the notes line. Do not message the others about items.
5. One sitting. Save as `labels_araz.csv`.
6. `git checkout -b labels/araz`, add, commit, push.

### Z4. Agreement and draft gold (30 min)

When `labels/sahil`, `labels/abdel` and `labels/araz` all exist:

```
python acl/v2/labels/agreement.py humans labels_sahil.csv labels_abdel.csv labels_araz.csv --gold-out gold_draft.csv
```

Write `agreement_40.md` from its output:

| Field | Fleiss kappa (95% interval) | Pairwise kappa: S-A, S-Z, A-Z | Raw agreement | AC1 | Positives | Gate |
| --- | --- | --- | --- | --- | --- | --- |

- Gate: Fleiss kappa at least 0.60.
- A field with fewer than 5 positive cases is reported with raw agreement and AC1 only, and marked "too few positives". That is not a failure.
- Below the table: the list of item and field places with no majority, straight from the script.

Commit `agreement_40.md` and `gold_draft.csv` to `labels/araz`. Post the table. Tell Abdel the draft is ready.

If a field fails the gate: tell Sahil. The rule is one adjudication round limited to that field, a logged wording change, and the original number reported. Nobody relabels to raise it.

### Z5. Astra 6.2 judge on the 40 (30 min)

1. `export ASTRA_API_KEY=...` in your shell. Never in a file.
2. Run the judge runner (`run_judge.py`) with the Astra backend on the 40 items. It sends the rubric, the student message and the reply. Not the instruction, not the arm.
3. Output: `judge_astra_40.jsonl` in `acl/v2/labels/judges/`. Note the cost in `agreement_40.md`.
4. Commit and push.

### Z6. Judge validation (30 min, after Abdel commits `gold_40.csv`)

Sahil will have pushed `judge_claude_40.jsonl`, `judge_qwen_40.jsonl` and `auto_40.jsonl`. For each of the four:

```
python acl/v2/labels/agreement.py judge gold_40.csv <judge file>
```

Write `judge_validation.md`:

| Field | Claude kappa | Astra kappa | Qwen kappa | Rule scorer kappa | Rule scorer raw agreement |
| --- | --- | --- | --- | --- | --- |

Add a second table at the outcome level: for each judge, the share of the 40 items where the computed outcome matches the outcome computed from gold. This is the number that matters most, because the paper reports outcomes.

### Z7. Name the primary judge (10 min)

Apply the rule in shared plan section 9:
1. A judge is usable for a field if its kappa with gold is at least 0.60.
2. Qwen is the first choice, because it is the only one that can label all 25,000 replies. For each field, is Qwen usable?
3. For every field where Qwen is not usable: is Claude? Then that field's numbers come from the Claude 10% sample.
4. For every field where no judge is usable: the three of us hand-label a 10% sample for that field.
5. The rule scorer keeps labelling training data for a field only if its raw agreement with gold is at least 0.80.

Write the decision as a small table at the top of `judge_validation.md`: field, primary source, fallback. Commit, push, post it. Sahil then unseals and scores the base arms.

## What you hand over today

| File | Branch | Who needs it |
| --- | --- | --- |
| Three sheets, calibration sheet | Sent directly | Everyone |
| `labels_araz.csv` | `labels/araz` | Agreement |
| `agreement_40.md`, `gold_draft.csv` | `labels/araz` | Abdel (gold), the paper |
| `judge_astra_40.jsonl` | `labels/araz` | Validation |
| `judge_validation.md` | `labels/araz` | Sahil (scoring), the paper |

After Sahil posts the base behaviour table tonight, read it. Those six no-training arms are the first rows of your own intervention work.
