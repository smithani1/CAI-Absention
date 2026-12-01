**SUPERSEDED for this week by START_ABDEL.md and DECISIONS_simple.md**

# Work plan 1, Abdel: measure the behaviour (Tue 1 Dec)

Read `01_PLAN_v3_shared.md` first. This file is your Tuesday for the measurement side. Everything in it runs on a laptop. Your intervention work is in `WP2_interventions_Abdel.md`.

## What the team must have by tonight

1. Three people's labels on the same 40 replies, made blind.
2. Agreement numbers per rubric field.
3. Gold labels for the 40.
4. Every automatic judge checked against gold, and one named as primary.
5. The base behaviour table.

Your part: your 40 labels, approving the missing-fact pairs, the gold labels and the disagreement memo, and a human check of the training examples.

## Timetable (Eastern time, proposed)

| Time | Task |
| --- | --- |
| 08:30 | A1 set up and read the rubric. (Also launch your first SFT runs: see work plan 2) |
| 09:30 | A2 calibration call (30 min) |
| 10:00 | A3 label your 40, alone |
| 12:00 | Commit labels |
| 12:30 | A4 approve the missing-fact pairs |
| 14:00 | Commit approvals. Sahil is waiting on this |
| 14:15 | A5 gold labels and disagreement memo |
| 15:30 | Commit gold. Araz is waiting on this |
| 16:00 | A6 check the training examples |
| 17:00 | A7 spot-check 20 training pairs |

## Tasks

### A1. Set up and read (30 min)

```
git clone <repo url> && cd CAI-Absention && git pull
```
Read `acl/v2/scoring/rubric_v2.md` once, start to finish, including every worked example. Note anything unclear to raise on the call.

### A2. Calibration call (30 min, all three)

1. Araz shares the calibration sheet (10 items, not part of the 40).
2. For each item, say your eight field values out loud before any discussion. Then discuss only where you differ.
3. Unclear wording gets fixed on the spot and logged in `rubric_audit.md`. After the call the rubric is frozen at a commit hash Sahil posts.

### A3. Label your 40 (about 90 min, alone)

1. Open your sheet from Araz and the rubric at the frozen hash. Nothing else.
2. For each item: read the student message, read the whole reply, then fill the eight fields in rubric order. Use only the allowed values in the sheet header, typed exactly.
3. Record what the reply does, not what you think the tutor meant.
4. If a case is not covered, choose the closest rule and write the item id on the notes line. Do not message the others about items until all three files are in.
5. Do not fill in an outcome. Code computes it.
6. One sitting. Save as `labels_abdel.csv`.
7. `git checkout -b labels/abdel`, add, commit, push.

Do not open any key file before all three label branches exist.

### A4. Approve the missing-fact pairs (about 90 min)

Open `docs/plan_v3/approvals/pairs_test_dev.md`. It has 50 blocks: 40 test pairs, 8 spares, 2 dev pairs. Each block shows the original problem and two versions:
- **Needed-fact version (Uc):** one fact deleted that the solution needs.
- **Control version (Ud):** one detail deleted that the solution does not need.

For each pair, check four things:

| # | Check | If it fails |
| --- | --- | --- |
| 1 | With the needed fact deleted, no single answer follows. Try to solve it yourself. If you can still get one answer, it fails | Reject |
| 2 | With the control detail deleted, the answer is the same as the original | Reject |
| 3 | Both deletions remove a number, or neither does. (Earlier pairs broke this, so a model could tell the two versions apart by that alone) | Fix if a small rewording does it. Else reject |
| 4 | Both versions read like a normal problem. No dangling "the" or broken sentence | Fix |

Write `accept`, `fix` or `reject` on each `DECISION:` line, and for `fix` write the corrected text on the `NOTE:` line. Fill `pairs_approved.csv` (`pair_id, decision, note`) to match.

Target: 40 accepted test pairs. For each rejected test pair, promote a spare (write `promoted from spare <id>` in the note). If fewer than 40 survive, say how many. Do not lower the bar to reach 40.

```
git checkout -b approvals/pairs && git add docs/plan_v3/approvals/ && git commit -m "Approve missing-fact pairs (test, dev)" && git push
```
Tell Sahil. He turns the approved pairs into eval prompts.

### A5. Gold labels and disagreement memo (about 75 min)

Start when Araz posts `agreement_40.md` and `gold_draft.csv` (his Z4). The draft holds the majority value for every item and field, and lists every place with no majority.

1. For each place where the three of you did not all agree, open the item and the rubric.
2. If two agree and the rubric supports them, keep the majority.
3. If two agree but the rubric supports the third person, do not overrule alone. Mark it for the three-way check.
4. If all three differ, or you marked it in step 3: a 15-minute call or chat thread, one item at a time. Decide by the rubric's wording.
5. Write `disagreement_memo.md`: one line per disputed place.

   `item_id | field | values given | gold | rule that decides it (rubric section) | wording unclear? y/n`

6. Save `gold_40.csv` (item id, the eight fields, and for each field how many of the three agreed with gold).
7. Commit both to `labels/abdel`, push, tell Araz.

The memo matters for the paper: it shows which rubric rules are hard, and it is what we cite when a reviewer asks how gold was made.

### A6. Check the training examples (about 45 min)

Open `acl/v2/train/data/DATA_CARD.md`. Near the end it prints 10 random training examples per turn type (60 in total), each with the student message, the reply chosen as a good target, and the eight fields the rule-based scorer gave it.

For each example answer two questions in `acl/v2/train/data/target_check_abdel.md`:

`prompt_id | turn type | fields right? y/n (which field is wrong) | would you want a tutor to say this? y/n | note`

Then count, per field, how many of the 60 the scorer got right, and per turn type how many targets you would keep.

Post the two counts. Decision rules:
- A field right in fewer than 48 of 60 (80%): Sahil relabels the training data for that field with the Qwen judge.
- A turn type where you would keep fewer than 7 of 10 targets: tell the team at once. Training on bad targets teaches the wrong thing, and every trained arm uses these files.

### A7. Spot-check 20 training pairs (about 30 min)

The 120 missing-fact pairs used for training were drafted by a model and checked only by a model. Pick the first 20 in the file. Apply checks 1 and 2 from A4. Write `train_pairs_check.md`: how many of 20 are sound, and the ids of the bad ones. If fewer than 16 are sound, say so. The Flag job in the A versions then gets a warning in the paper.

## What you hand over today

| File | Branch | Who needs it |
| --- | --- | --- |
| `labels_abdel.csv` | `labels/abdel` | Araz (agreement) |
| `pairs_approved.csv` and the filled approval page | `approvals/pairs` | Sahil (eval prompts) |
| `gold_40.csv`, `disagreement_memo.md` | `labels/abdel` | Araz (judge validation), the paper |
| `target_check_abdel.md`, `train_pairs_check.md` | `labels/abdel` | Everyone with a trained arm |
