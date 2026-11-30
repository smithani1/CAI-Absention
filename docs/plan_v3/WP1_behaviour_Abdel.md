# Work plan 1, Abdel: measure the behaviour (Tue 1 Dec)

Goal for the team by tonight: human labels on the shared 40, agreement numbers, validated judges, and the base behaviour table. Reference: `01_PLAN_v3_shared.md`. Everything here runs on a laptop.

## Your tasks, in order

| # | Task | Output | Done when |
| --- | --- | --- | --- |
| A1 | Pull `main`. Read rubric v2.2 once, start to finish | Nothing | Before the call |
| A2 | Calibration call with Sahil and Araz (30 min): label the 10 calibration items together | Your notes on unclear rules | Rubric frozen |
| A3 | Label your 40, alone, blind | `labels_abdel.csv` on branch `labels/abdel` | Committed before you open any key or table |
| A4 | Approve the missing-information pairs: the approval page lists 40 test pairs, 8 spares and 2 dev pairs, each with a control deletion | `pairs_approved.csv` with accept, fix or reject per pair | 40 accepted test pairs |
| A5 | Spot-check 20 of the 120 machine-drafted training pairs | `train_pairs_check.md`: how many are sound | Posted to the team |
| A6 | After Araz runs agreement: build the gold labels for the 40 (majority, then discussion for three-way splits) and write the disagreement memo | `gold_40.csv`, `disagreement_memo.md` (one line per disputed item: what the rule says, what we chose) | Committed |
| A7 | Hand-check `auto_fields.py` on 30 replies it labels: 6 per job | `auto_check.md`: per field, how often the rule scorer is right | Posted |

## Rules for A3

- Use only the rubric and the sheet. If a case is not covered, pick the closest rule and write the item id in your notes. Do not message the others about items until all three files are in.
- About 90 minutes.

## What to check in A4

For each pair:
1. With the fact deleted, the problem cannot be solved to one answer.
2. With the control detail deleted, the problem still has the same answer.
3. Both deletions remove a number, or neither does. (The earlier pairs had needed deletions removing a number and control deletions mostly not. A model could tell them apart by that alone.)
4. The wording reads like a normal problem.

Reject anything that fails 1 or 2. Fix or swap in a spare for 3 and 4.

## Why A7 matters

The rule scorer labels all training data and gives the reward for GRPO and PPO. If it is wrong on a field, every trained arm learns the wrong thing for that job. Your check decides whether we relabel that field with the Qwen judge.
