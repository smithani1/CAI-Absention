# Work plan 1, Sahil: measure the behaviour (Tue 1 Dec)

Goal for the team by tonight: human labels on the shared 40, agreement numbers, validated judges, and the base behaviour table. Reference: `01_PLAN_v3_shared.md`.

## Your tasks, in order

| # | Task | Output | Done when |
| --- | --- | --- | --- |
| S1 | Read `STATUS_v3.md` from the overnight run. Sign amendment 3. Approve the 80 near-miss values | Signed file, approval commit | Before 09:30 |
| S2 | Calibration call with Abdel and Araz (30 min): label the 10 calibration items together, settle rubric wording | Rubric v2.2 frozen, notes in `rubric_audit.md` | Rubric commit hash posted to the team |
| S3 | Label your 40, alone, blind | `labels_sahil.csv` on branch `labels/sahil` | Committed before you open any key or any table |
| S4 | Claude Opus 5.5 judge on the 40 (prompt caching on, rubric as the cached prefix). Get the price estimate from the script first. Cap $5 | `judge_claude_40.jsonl`, ledger row | After all three label files are committed |
| S5 | Local Qwen judge on the 40 | `judge_qwen_40.jsonl` | Same |
| S6 | Rule scorer on the 40 | `auto_40.jsonl` | Same |
| S7 | After Araz reports the gate: unseal the base arms. Score with the primary judge (the one Araz's validation picks). Cap for Claude on base arms: $30 | Base behaviour table per job per instruction, with intervals | Table and raw files committed |
| S8 | Read the table against the signed rules for E1 and E2. Write five lines: what held, what did not | `behaviour_readout.md` | Posted to the team |

## Rules for S3

- Use only the rubric and the sheet. No instruction text, no arm names, no tables.
- Do not look at any output of the overnight run that is split by instruction until S3 is committed. `STATUS_v3.md` is safe to read.
- About 90 minutes. Do it in one sitting.

## What the base behaviour table must show

One row per no-training arm (P0, P1, P2x, PS, answer key, dummy note), one column per job from the shared plan section 2, plus the two guards. This is the "before" picture every intervention is compared with. It also fills the first rows of the report card (figure F1).

## If the agreement gate fails for a field

Follow `agreement.py` and the rubric: one adjudication round, log the wording change, report the number as it is. Do not relabel until it passes.
