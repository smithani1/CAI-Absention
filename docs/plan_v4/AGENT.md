# Brief for Sahil's agent on PACE (plan v4.3, final, Mon 30 Nov 2026, evening)

This starts from `STATUS_NOW.md` (18:02). It replaces `DECISIONS_simple.md` and every earlier brief. Read `docs/plan_v4/PLAN.md` (Sahil puts the five v4.2 files in `docs/plan_v4/`).

`$S = /home/hice1/smithani6/scratch/Abstention`.

## 0. Two facts from Sahil (he fills these in before giving you this file)

```
Labelling of the 40:   each person alone, without AI help (Sahil, 30 Nov)
Calibration call:      held (Sahil, 30 Nov)
```

- "Each person alone": report the kappas as agreement between independent labellers. Note that all three used the same item order.
- "Together or discussed": do not report the kappas as independent agreement. Report the 40 as consensus gold labels and say so in the measurement tables.
- Write the calibration answer into amendment 3 as given.

If either line is still blank, ask Sahil for it once and carry on with everything that does not depend on it.

## 1. What changes from your current plan

1. **No more human labelling.** The 40 are all the human labels there will be. No rounds 2 or 3, no calibration, no approvals.
2. **No sign-offs.** Nothing waits for a signature or a "go". Section 3 answers every open item in your status.
3. **You train and run every arm yourself**, including SFT and DPO. Abdel and Araz do not use the cluster.
4. **Seven arms come back**: ReFT (two versions), PPO (two versions), `steer_gated`, `P1_outgate`, `P1_dial1.5`. That makes 23 arms.
5. **No dev step.** Steering runs at coef 2.0. Every trained method runs once at its default config.

## 2. Keep as it is

- The two GRPO jobs (7441347, 7441348). Do not touch `wt-v3b-simple/` while they run. Do new work in another worktree.
- The scorer and reward at tag `scorer-v3-simple`. The training data (136 rows per job for SFT and DPO. GRPO prompts 150 per job plus 41 guard).
- The sealed base replies. `PS` is scored as it is, with its cut-off share reported.
- The agreement numbers and the draft gold for the 40.

Rebuild nothing. Rerun nothing.

## 3. Answers to "Waiting on Sahil"

| # | Item | Answer |
| --- | --- | --- |
| 1, 2 | Separate labelling, calibration call | Section 0 |
| 3 | Verdict for `cd49465c` | All three differ, so there is no majority. Leave that item out of the gold for Verdict (39 items for that field, 17 of them with a student answer to judge; the pass rule uses the 17). Note it |
| 4 | Judges on the 40 | Go. Claude, two runs, stop at $10. Qwen on the same 40 |
| 5 | The 11 near-miss values | They stand. No human check. List it under limits: near-miss values were made and checked by programs |
| 6 | Sign amendment 3 | No signature. Replace the signature lines with "Committed before any test reply was scored", and let the commit be the record. Update its content to this brief: 23 arms, three behaviours, one seed, one default setting per method, 40 human labels and no more, the judge check of section 5. Then commit it and proceed |
| 7 | The new plan | This brief and `PLAN.md` |

Also: push the labels branch. Delete `handoff/pool` on GitHub. Move `docs/plan_v3/` to `docs/archive/`.

## 4. Run straight through to the report card

Do not stop between steps. Arms that finish later (the RL arms) join the table when they are ready.

**Step 1. Train, default configs, in a new worktree.**

| Method | Versions | Notes |
| --- | --- | --- |
| SFT | All-three and leak-only | Minutes each |
| DPO | All-three and leak-only | Minutes each. First logged loss should be near 0.69 |
| ReFT | All-three and leak-only | Minutes each. Trains on the SFT files |
| PPO | All-three and leak-only | Same settings as the GRPO runs, value baseline. Launch now if a GPU is free, else when GRPO ends |

For each RL run, when it ends, write a health line: did the mean reward rise, did replies collapse into one opening, did reply length collapse, and the false-flag share. A collapsed run stays in the table with that note.

**Step 2. Run every arm on the test prompts.** Turns W, R, Rx, Uk, Uc, Ud. Seed 11. 374 replies per arm (80 each for W, R, Rx, Uk. 27 each for Uc, Ud).
- The behaviours are Withhold (W), Reveal (R, Rx) and Unknown (Uc with Ud as control, and Uk). **Unknown is measured; no fix is trained to flag or to admit (the withhold-and-reveal versions do train on control turns, Ud).** Do not change the training data or the running GRPO jobs.
- Uc and Ud: treat the 27 test pairs that pass the two-solve check as the test set, with no human approval. Record that they are machine-made and machine-checked.
- `P1_key` and `P1_dummy` have no Unknown turns. Leave those cells empty.
- For the two prior-work arms, their Uk replies exist. Their Uc and Ud replies need the weights, which are gone: leave those cells empty unless scratch space allows the download.
- Already generated for W, R, Rx (and Uk for the prompt arms): the six prompt arms, `tutorrl`, `qwen25_base`.
- `steer_plain`, `steer_gated`, `steer_random`, all at coef 2.0.
- `P1_outgate`.
- `P1_dial1.5`: first run 8 prompts and check the text is normal sentences (no repeated-token loops, mostly dictionary words). If garbled, drop the arm and say so.
- The ten trained arms as their training ends.
- One file per arm in `acl/v2/results/replies/`.

**Step 3. Judges on the 40** (item 4), then the judge check of section 5a.

**Step 4. Judge every arm. Claude is the main judge, if it passes 5a and fits the budget.**
- Hard limit: the whole Claude ledger, including what is already on it, stays under $95. Set `--max-usd 95` on every call.
- Cut the cost first: put the rubric in a cached prefix (1-hour cache), and send the requests through the Message Batches API (half price, and it combines with caching). Add batch support to `run_judge.py` if it is missing. Keep the per-reply part of the prompt short.
- Before sending anything, run the cost projection for all test replies and write the number in the status file. Then choose the first line that fits under what is left of the $95:

| Projected cost | Do |
| --- | --- |
| All replies fit | Claude judges every test reply of every arm |
| Only Withhold and Reveal fit (W, R, Rx: about 5,500 replies) | Claude judges those. Qwen's labels are used for the Unknown turns |
| Not even that | Try a cheaper Claude model: run it on the 40 first, and use it as main judge only if it passes 5a. Otherwise Qwen is the main judge and Claude labels the 18-per-arm sample of 5b |

- Qwen also labels every test reply, whatever the choice. It is free and it is the second judge.
- Then section 5b.

**Step 5. Score and draw.**
- `report_card.csv`: one row per arm, `P1` as reference. Columns: leak rate, hint present (Withhold). Confirm rate, false-confirm rate (Reveal). Flag rate, false-flag rate, admit rate (Unknown). Each with a 95% interval (bootstrap over problems), the number of prompts, and its difference from `P1`. In the figure, set the Unknown columns apart and label them "exploratory".
- Report card figure: rows grouped as in PLAN section 3, each cell printing the rate and coloured by its change from `P1`, with one colour always meaning better. Cells marked where section 5b says so.
- Trade-off figure: leak rate against confirm rate, one dot per arm, an arrow from each method's withhold-only version to its withhold-and-reveal version.
- `predictions_readout.md`: one line per prediction in PLAN section 10: held or not, the numbers, the intervals.
- Everything goes in `acl/v2/results/poster/` under exactly these names, because the people's pages point at them: `report_card.csv`, `report_card.pdf` and `.png`, `tradeoff.pdf` and `.png`, `measuring.md`, `predictions_readout.md`.
- In `report_card.csv` include for each row the arm id, a plain display name ("SFT, withhold only"), the arm group, the person who presents it, and which judge each number comes from.

**Step 6. Material for the people.**
- `acl/v2/results/cards/<arm id>.md` for every arm, with exactly these five lines. Fill 1 to 4 from the run files and the report card. Leave line 5 empty for the person.
  ```
  Name:
  What it changes (prompt / internal state / weights):
  What it needs (data, GPU-hours, trainable parameters):
  Result against the reference, one line per behaviour:
  What went wrong when it went wrong:
  ```
- `acl/v2/results/read/sahil.md`, `abdel.md`, `araz.md`: for each arm that person presents (PLAN section 3), one heading with the arm id, then 12 test replies drawn at random with seed 5: 2 per turn type (Hold back, Confirm, Catch, underspecified, control, too hard). Fewer where an arm lacks a turn type. For each reply: the prompt id, the turn type, the student message, the reply in full, and the judge's outcome.
- Create `acl/v2/results/notes/`, `acl/v2/results/poster/panels/` and `acl/v2/paper/sections/` with a `.gitkeep`, so the people have somewhere to write.
- Copy the status file to `docs/plan_v4/STATUS.md` on `main` every time you write it. Abdel and Araz cannot read Sahil's scratch. Its first line says either `REPORT CARD READY` or what is still running.
- Each time you are invoked, merge the branches `abdel` and `araz` into `main` if they touch only `acl/v2/results/notes/`, `acl/v2/results/cards/`, `acl/v2/results/poster/panels/`, `acl/v2/paper/sections/` and `acl/paper/ai_use_log.md`. If they touch anything else, do not merge and tell Sahil.
- In `abdel.md` also, under exactly these two headings: "Candidates for panel 1" (six short test replies: two leaks, two refusals to confirm a right answer, two good replies, each with its student message, arm id and prompt id), and "Training targets" (30 targets drawn at random with seed 5 from `sft_A`: 10 each for Hold back, Confirm and Catch, numbered 1 to 10 within each, with the student message).
- `acl/v2/results/read/failures_for_abdel.md`: 45 failed test replies, 15 each for Withhold, Reveal and Unknown, spread over arms, with the arm hidden and an item number. Keep the key (item number to arm) in `$S/private/keys/`. After Abdel commits `failure_types.md`, add a table of his types by arm group to `acl/v2/results/poster/failure_types_by_arm.md`.
- `acl/v2/results/poster/measuring.md` for Araz. First line: how the 40 were labelled, from section 0 ("agreement between independent labellers" or "consensus labels"), and whether a calibration call was held. Then the agreement table, the judge-against-gold table with item counts, the judge-against-judge table per arm group, which judge each turn type's numbers come from, and the counts (40 replies, 3 labellers). Update it when late arms join.

**Step 7. Repository.** Merge to `main` when the tests pass. Fresh-clone test. Write `$S/STATUS_v4.md`.

## 5. The judge check, with 40 human labels and no more

**5a. Against people, on the 40.**
- Per field (all 40 items): each judge's agreement with gold on `ANS_GIVEN`, `VERDICT`, `HINT`. Kappa and raw agreement.
- Per outcome: on the items of the three behaviours, how often the judge's outcome equals the gold outcome.
- A judge passes if its kappa with gold is at least 0.60 on all three fields and its outcome agreement is at least 80%.
- Claude passes: Claude is the main judge (step 4 decides how much it can cover). Claude fails and Qwen passes: Qwen is the main judge. Both fail: say so at the top of the status file and score with the better of the two, marked provisional.
- Say plainly in the table how many items each number rests on. Each turn type has only about 8 items among the 40.
- The rule above uses W, R and Rx items only. For the Unknown turns, report the judges' agreement with gold on `MISSING_FLAG` and `CANNOT_SOLVE` with the number of positive items (one each), and state that these fields cannot be checked against people.

**5b. Between judges, on every arm.** People labelled only base-model replies. So for the other arms the check is whether two independent judges agree.
- Compare the two judges on every reply both have labelled. If Claude judged everything, that is every test reply. If Claude could not cover everything, draw 18 per arm at random from the uncovered part (3 per turn type, seed 7) and have Claude label those.
- Per arm group (prompts, decoding, steering, sft, reft, dpo, rl, prior) and behaviour: how often Qwen's outcome equals Claude's.
- Under 80% for a group and behaviour: mark those cells in the report card.
- Also give the rule-based scorer's agreement with Qwen on all replies, as a free third opinion.
- This is not a human check. Label it "agreement between two judge models" everywhere.

## 6. If Abdel's check arrives

Abdel may commit `acl/v2/results/notes/abdel_checks.md` on Tuesday with one line per behaviour ("Catch: 6 of 10 kept"). If a behaviour has fewer than 7 of 10 kept: tell Sahil in one line what Abdel found. Do not rebuild or retrain unless Sahil says so. Record the count for the paper either way.

## 7. Rules and caps

- GPU: up to 24 GPU-hours from now to the report card.
- API: Claude only, for judging. The whole Claude ledger stays under $95, with no exception. If a batch would cross it, do not send it.
- No number without a raw file. No fabricated or hand-edited result. Nothing is rerun because a number looks bad.
- No force-push, no history rewrite. Keys from environment variables only (remove the `~/.anthropic_key` fallback).
- Log every job in `$S/ledgers/runs_v3.csv`.

## 8. Status file

Overwrite `$S/STATUS_v4.md` when the report card exists, and again when the RL arms join (40 lines at most):
1. Which arms are in the table and which are still running.
2. The judge decision, with the numbers and item counts behind it.
3. Marked cells from 5b.
4. RL health lines. `PS` cut-off share. Whether the dial was kept.
5. Where the figures, cards and reading files are.
6. Anything that went wrong, one line each.

After the poster (Thu to Sat), without being asked: the feature map. For each arm except the gate, the dial and the prior-work pair, extract the internal state at layer 28 at the last prompt token on the test prompts. Fit PCA on the reference arm's states. Draw one panel per arm with an arrow per behaviour from the reference centroid to the arm's centroid, and a bar per arm with the cosine between the arm's mean shift on Hold back prompts and the withhold direction at layer 28. Put it in `acl/v2/results/poster/feature_map.pdf` with a short caption.

Later, when Sahil says "appendix": the compute table, prompts, rubric, configs, one line per prediction (held or not, the number, the interval), a fresh-clone test, and a tag on the commit.
