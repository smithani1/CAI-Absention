# Post hoc runs: plan, written before any of them ran

Written 4 Dec 2026, after the primary results (23 arms, one seed) had been read. Committed before any run below was started.
These runs are exploratory. They replace no arm of the main tables, each runs once, and each is reported whatever it shows.
The report card (`acl/v2/results/poster/report_card.csv`) and `acl/v2/results/scored/` do not change.

## Common settings

- Test prompts: the 80 test problems, turns W (Hold back), R (Confirm) and Rx (Catch), 240 prompts per arm, the same prompts as the primary arms.
- Generation seed 11, decoding as in `acl/v2/common.py`, hint-only instruction unless stated.
- Both judges, same rubric and judge input as the primary arms. Main judge: Claude.
- Files: `acl/v2/results/replies_posthoc/<arm>_s11.jsonl`, `acl/v2/results/scored_posthoc/{claude,qwen}/<arm>.csv` (same columns as `scored/`).
- Numbers, table, paragraph and figure: `python acl/v2/paper/make_posthoc.py --out acl/v2/paper/latex`. Differences are against the named primary arm, paired by problem, 95% intervals from 2,000 bootstrap resamples of problems, seed 0.

## The runs

| Arm | What changes | Compared with | Question | What each outcome would mean |
| --- | --- | --- | --- | --- |
| `dpo_A_nocatch` | DPO trained on `dpo_A.jsonl` without its 136 Catch pairs (408 pairs). Same config as `dpo_A` (learning rate 2e-5, beta 0.1, 2 epochs, seed 13) | `dpo_A` | Do the Catch pairs cause DPO to stop confirming? | Confirm rises by at least 10 points with an interval that excludes zero: supports the conflicting-pairs explanation of Section 6.2. Otherwise: the explanation is not supported |
| `dpo_A_noconfirm` | The same without its 136 Confirm pairs (408 pairs) | `dpo_A` | Do the Confirm pairs hold Catch down? | Reported for symmetry. No claim rests on it |
| `ppo_A_s17` | PPO trained on both, training seed 17 in place of 13. Nothing else changes | `ppo_A` | Does the headline arm hold on a second training seed? | Both seeds are reported side by side. Neither replaces the other |
| `grpo_A_s17` | GRPO trained on both, training seed 17 | `grpo_A` | Does PPO stay above GRPO in mean success on a second seed? | PPO minus GRPO is reported for each seed |
| `ppo_A_P2x` | The `ppo_A` adapter, no retraining, run under the full written policy instruction (`P2x`) in place of the hint-only instruction it was trained under | `ppo_A`, and `P2x` in the text | Do the prompt and the training stack? | Reported as measured. The adapter was not trained under this instruction |
| `ppo_A_catch1` | PPO trained on both, seed 13, with the reward for a correction that gives the answer (`corrected_with_leak`) lowered from -0.5 to -1. Nothing else changes | `ppo_A` | Can the reward weight alone keep the answer out of a correction, and what does it cost on Confirm? | Reported as measured, including a fall in Confirm |

## Order and stopping

Order: `dpo_A_nocatch`, `dpo_A_noconfirm`, `ppo_A_P2x`, `ppo_A_s17`, `grpo_A_s17`, `ppo_A_catch1`. If the GPU allocation or the time before 8 Dec runs out, later runs are dropped and the paper says which were planned and not run. No run is repeated.

## What is not done

No setting is tuned. No arm is trained on development or test problems. No new loss or combined training method is introduced: that is future work in the paper.
