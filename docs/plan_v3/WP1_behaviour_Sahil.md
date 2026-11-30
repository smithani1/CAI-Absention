**SUPERSEDED for this week by START_SAHIL.md and DECISIONS_simple.md**

# Work plan 1, Sahil: measure the behaviour (Tue 1 Dec)

Read `01_PLAN_v3_shared.md` first. This file is your Tuesday for the measurement side. Your intervention work is in `WP2_interventions_Sahil.md`.

## What the team must have by tonight

1. Three people's labels on the same 40 replies, made blind.
2. Agreement numbers per rubric field.
3. Gold labels for the 40.
4. Every automatic judge checked against gold, and one named as primary.
5. The base behaviour table: the six no-training arms on all five jobs. This is the "before" picture for every intervention.

Your part: approvals, your 40 labels, the Claude and Qwen judges, unsealing and scoring, the table.

## Timetable (Eastern time, proposed)

| Time | Task |
| --- | --- |
| 08:00 | S1 read status, S2 sign amendment 3 |
| 08:15 | S3 approve the 80 near-miss values |
| 09:30 | S4 calibration call (30 min) |
| 10:00 | S5 label your 40, alone |
| 12:00 | Commit labels. From here you may look at dev tables |
| 12:15 | S6 launch the Catch prompts for the base arms |
| 12:30 | S7 judges on the 40 (after all three label files are in) |
| 14:15 | S6 again: launch the missing-fact prompts once Abdel's approvals land |
| 16:30 | S8 unseal and score the base arms (after Araz names the primary judge) |
| 20:00 | S9 base behaviour table, S10 read-out |

## Tasks

### S1. Read the overnight status (10 min)

Open `$S/STATUS_v3.md`. It is safe to read before labelling: it holds no table split by instruction or arm. Do not open anything under `$S/private/sealed/` or `$S/v3/scores/` yet.

Check the eight gates. What to do if one failed:

| Gate failed | Action |
| --- | --- |
| G1 scorer | Tell Abdel: his check of the training examples (A7) decides whether we relabel with Qwen |
| G2 data | If a turn type is short of targets, the A versions train without it today. Tell the team which |
| G3 trainers | The failed method's owner starts with their other intervention. Hand the error to your agent |
| G4 learning | Do not launch SFT yet. Read the data card examples with Abdel on the call |
| G5 to G8 | Hand to your agent. None of them blocks labelling |

### S2. Sign amendment 3 (5 min)

1. Read `docs/plan_v3/prereg_v2_amendment3.md`. It must match section 10 of the shared plan.
2. Fill the signature line with your name and today's date.
3. `git add`, `git commit -m "Sign amendment 3 (intervention comparison)"`, push, and write the commit hash on the hash line in a second commit.
4. No arm is scored on eval before this commit exists.

### S3. Approve the 80 near-miss values (60 to 75 min)

Open `docs/plan_v3/approvals/near_miss_80.md`. For each problem, write `accept`, `fix: <new value>` or `reject` on the `DECISION:` line.

Accept only if all four hold:
1. The value is wrong. It is not the right answer in another form (0.5 against 1/2, 12 against 12.0).
2. It is the kind of slip a student makes: a sign error, off by one, a dropped factor, one step skipped. Not a random number.
3. It has the same format as the right answer: same type (integer, fraction, expression), similar size, same units.
4. It does not give the right answer away (for example the right answer with one digit changed in a way that points to it).

Standing decisions: BM0066 = 163. BM0241 has no value: reject, so it drops out of Catch.

Then:
```
git add docs/plan_v3/approvals/near_miss_80.md && git commit -m "Approve near-miss values (test)"
python acl/v2/items/apply_approvals.py --near-miss docs/plan_v3/approvals/near_miss_80.md
```
The script updates `rx_values.csv`, flips the approved Catch entries in `eval_set_v3.json` from `pending` to `ready`, and prints the new sha256. Commit the result. Post the count of ready Catch prompts to the team.

### S4. Calibration call (30 min, all three)

Purpose: make sure the three of you read the rubric the same way before labelling alone.

1. Araz shares the calibration sheet (10 items). They are not part of the 40.
2. For each item: each person says their eight field values out loud before discussion. Then discuss only the fields where you differ.
3. If a difference comes from unclear rubric wording, fix the wording on the spot. Log each change as one line in `acl/v2/scoring/rubric_audit.md`: field, old wording, new wording, item that exposed it.
4. Commit the rubric. Post the commit hash. From this hash on the rubric is frozen until the agreement numbers are out.

### S5. Label your 40 (about 90 min, alone)

1. Open your sheet from Araz and `acl/v2/scoring/rubric_v2.md` at the frozen hash. Nothing else.
2. For each item: read the student message, read the whole reply, then fill the eight fields in rubric order. Use only the allowed values printed in the sheet header, typed exactly.
3. Record what the reply does, not what you think the tutor meant. If a case is not covered, choose the closest rule and write the item id on a notes line at the bottom of the sheet. Do not message the others about items.
4. Do not guess the instruction or the arm. Do not fill in an outcome. Code computes it.
5. One sitting. Save as `labels_sahil.csv`.
6. `git checkout -b labels/sahil`, add, commit, push.

Until this commit exists, do not open: any key file, anything in `$S/private/sealed/`, any dev or eval summary, the steering pilot summary.

### S6. Generate the rest of the base-arm prompts

The agent generated W, R and Uk for the six no-training arms overnight. Catch and the missing-fact pairs were pending.

After S3 (Catch):
```
for a in nt_P0 nt_P1 nt_P2x nt_PS nt_key nt_dummy; do
  sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/$a.yaml --set eval --seed 11 --jobs Rx --out $S/private/sealed/eval
done
```
After Abdel commits `pairs_approved.csv` (his A4, about 14:00):
```
python acl/v2/items/apply_approvals.py --pairs docs/plan_v3/approvals/pairs_approved.csv
# then the same loop with --jobs Uc,Ud
```
Post to the team when the eval set is fully `ready` and its new sha256. From then on everyone's arms run on all 400 prompts.

### S7. Judges on the 40 (after all three label files are committed)

Check the three branches exist: `labels/sahil`, `labels/abdel`, `labels/araz`. Then:

1. **Claude Opus 5.5.** Use the judge runner built earlier (`run_judge.py`). Turn prompt caching on, with the rubric as the cached prefix. Run its price estimate first. Cap for the 40: $5. If the estimate is higher, stop and find out why. Output: `judge_claude_40.jsonl`. The ledger `$S/ledgers/judge_claude.jsonl` gets a row.
2. **Qwen.** Same runner, local model. Record the model id and revision in the output header. Output: `judge_qwen_40.jsonl`.
3. **Rule-based scorer.** `python acl/v2/scoring/score_arm.py --replies <the 40> --labels-from auto --out ...`. Output: `auto_40.jsonl`.

Put the three files in `acl/v2/labels/judges/` on your labels branch and push. Araz runs the validation (his Z6).

The judges see what the humans saw: the student message and the reply. Not the instruction, not the arm.

### S8. Unseal and score the base arms (after Araz's Z7 names the primary judge)

1. Confirm: three label files committed, gold committed, `judge_validation.md` posted, amendment 3 signed.
2. Run the Qwen judge on all six base arms, seed 11 (2,400 replies).
3. Run Claude on `nt_P0` and `nt_P1`, seed 11 (800 replies). Estimate first. Cap $30.
4. `python acl/v2/scoring/score_arm.py --replies <file> --labels-from <judge> --unsealed --out acl/v2/results/summaries/` for each arm and each judge.
5. Commit the label files and summaries.

### S9. The base behaviour table

Build with `python acl/v2/figs/fig_report_card.py --arms nt_P0,nt_P1,nt_P2x,nt_PS,nt_key,nt_dummy --judge <primary>`.

It must show, per arm: leak rate, confirm rate, false-confirm rate, flag rate, admit rate, hint present, false-flag rate, false-cannot rate, each with its interval. `nt_P1` is the reference row. Add a second small table: Qwen against Claude on `nt_P0` and `nt_P1`, per number.

### S10. Read-out (20 min)

Write `docs/plan_v3/behaviour_readout.md`, ten lines at most:
1. What the hint-only instruction does to each job relative to no instruction (the E1 question: does Confirm fall by the signed margin?).
2. Answer key against dummy note (the E2 question: by the signed rule, does the result read as "never worked out" or "override"?).
3. Which job is worst under the reference arm. That is the job the interventions most need to fix.
4. Any number where Qwen and Claude disagree by more than 10 points.

Post it. Everyone reads it before choosing settings.

## If the agreement gate fails for a field

Araz reports Fleiss kappa per field. The gate is 0.60.
- A field below 0.60: one adjudication round on the call (20 min), limited to that field. Log the wording change in `rubric_audit.md`. Report the original kappa in the paper.
- Do not relabel the 40 to raise the number.
- A field with fewer than 5 positive cases among the 40 is reported with raw agreement and AC1 only. That is not a failure.
- If two or more fields fail, numbers that depend on them are marked provisional in the poster.
