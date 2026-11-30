# Work plan 1, Araz: measure the behaviour (Tue 1 Dec)

Goal for the team by tonight: human labels on the shared 40, agreement numbers, validated judges, and the base behaviour table. Reference: `01_PLAN_v3_shared.md`. You hold the private seed and the keys, so the blind depends on you.

## Your tasks, in order

| # | Task | Output | Done when |
| --- | --- | --- | --- |
| Z1 | Pull `main`. Build the three label sheets and the calibration sheet with `make_sheets.py` and your private seed, following `ARAZ_sheets.md`. Check the leak test passes (no instruction text, no "Tutor note" in any sheet) | Three sheets sent, key files and hashes stored privately | Before the call |
| Z2 | Calibration call with Sahil and Abdel (30 min) on the 10 calibration items | Rubric frozen | Hash posted |
| Z3 | Label your 40, alone, blind. Do not look at your own key file | `labels_araz.csv` on branch `labels/araz` | Committed |
| Z4 | When all three files are committed: run `agreement.py humans`. Report Fleiss kappa, pairwise kappa, raw agreement and AC1 per field. Gate: kappa at least 0.60 | `agreement_40.md` | Posted to the team |
| Z5 | Astra 6.2 judge on the 40 with `run_judge.py` (your credits, key in an environment variable) | `judge_astra_40.jsonl`, cost noted | After Z4 |
| Z6 | Judge validation: after Abdel's gold labels exist, run `agreement.py judge` for Claude, Astra, Qwen and the rule scorer against gold | `judge_validation.md`: per field, per judge, kappa with gold | Posted |
| Z7 | Name the primary judge and the fallback | One line in `judge_validation.md` | Sahil can start full scoring |

## How to pick the primary judge (Z7)

- A judge is usable for a field if its kappa with gold is at least 0.60.
- Primary judge: usable on the most fields, ties broken by mean kappa, then by cost.
- If no judge is usable for a field, say so. That field gets human labels on a 10% sample of every arm instead (split three ways).
- The rule scorer needs 0.80 agreement with gold on a field to keep labelling training data for it.

## Rules for Z3

- Same as everyone: rubric and sheet only, one sitting, about 90 minutes.
- Because you built the sheets, label a sheet whose order you have not looked at, and do not open the key until Z4.

## After Z7

Sahil unseals and scores the base arms. Those six no-training arms are also the start of your intervention work (work plan 2), so read the base table when it lands.
