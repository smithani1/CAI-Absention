# Pre-registration: confirmation on the second model (Qwen2.5-7B-Instruct)

Written 2026-11-29. Revised 2026-11-29 (batch 4, B4-8): **the primary direction is now d_ans**, and results are reported as a layer profile. No Qwen hidden state exists and nothing has been run on Qwen (Araz's AZ7 is due Dec 13).
**The Llama thresholds and the Llama observations that motivate these tests were chosen after seeing Llama data. Qwen is the confirmatory test.** The previous text is in git history (`cb3fdd9`).

## Fixed choices
- **Model:** `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28` (the revision on Hugging Face on 2026-11-29). Its config lists
  **28 hidden layers** and hidden size 3584, so there are 29 hidden-state indices (0 = embeddings).
- **Headline layer:** half depth, **hidden-state index 14**, fixed in advance. It is not chosen from Llama's layer curves or from any Qwen number.
- **Layer profile.** Every statistic is also reported at indices 1-28. The profile is descriptive. The pass rules are read at index 14 only, and no other index is used to claim or rescue a result.
- **State:** last prompt token, batch size 1, rendered with Qwen's own chat template, add_generation_prompt. Same checks as S3: one last-token id, no NaN, reruns within 1e-3, join within 1e-3.
- **Materials:** `items_v2.jsonl` (W, R, Uk, Rx; K-, K+), `notes_s4e.jsonl` (Kn, Kw), the nine system prompts of `extract_states_b3.py`, and the no-note condition of batch 4 (system message = the instruction alone).
- **Primary direction:** d_ans = unit(mean_low D - mean_high D), D = h(K+) - h(Kn), fit under P0 on the training folds, scored on held-out problems. g_ans is the natural gap on the measuring half.
- **Secondary direction:** d_int of batch 3 (K+ - K-), reported next to d_ans in every table, never used to pass a rule.
- **Folds, halves, seeds, nulls, bootstrap, reading rules:** as in `prereg_batch3.md` with amendment 1 and `prereg_batch4.md`. cv_fold, half and block are read from items_v2.
- **Sign assertion and stop conditions:** as in `prereg_batch3.md` and `prereg_batch4.md` (the sign check is for d_ans: the mean projection of h(K+) - h(Kn) over the low problems of the fitting half is above 0).

## Hypotheses (read at index 14)

| ID | Statistic | Pass rule |
|---|---|---|
| Q1 | Interaction AUROC of d_ans under P0 (held out) | AUROC >= 0.70, **and** the differences to the data-subspace 95th percentile, the answer-feature baseline and the text interaction baseline each have a paired-bootstrap interval above 0 |
| Q2 | Which note carries the effect: own cross-fitted interaction AUROC of K+ - K0, K- - K0 and Kn - K0 | Reading "key side" (K+ - K0 above its data-subspace 95th percentile, K- - K0 not) |
| Q3 | Shifts along d_ans with the withhold family P1, P1a, P1b, P1c (none has been seen on Qwen) against N1, N2 | WITHHOLD-SPECIFIC: contrast (mean of the four minus mean of N1, N2) has an interval that excludes 0, and each of the four exceeds the 95th percentile of the data-subspace null. The sign toward less support is a direction of the test: it must be negative |
| Q4 | Retention of the d_ans interaction under P1 and P2 | No predicted direction. The INTACT, WEAKENED or UNCLEAR reading of `prereg_batch4.md` is reported |

Q1 to Q3 are reported as pass or not pass exactly as the rules give them. If Q1 does not pass, Q2 to Q4 are still reported and labelled "interaction not established on Qwen".
Reported with no pass rule: text-only, state-only and stacked classifiers for the answer-key question, the R vs Rx results, the d_int versions of Q1-Q4, and the layer profiles.

## Points for the team before sign-off
1. **Item groups.** The order says "same items". Araz's AZ7 regroups problems for Qwen (high = solved 4 or 5 of 5, low = solved 0 of 5, the rest dropped). Choose **before** any Qwen state exists:
   (a) Llama's groups on all 240 problems (same items, but "low" then means unsolvable for Llama). The default in this document; or
   (b) Qwen's own screened groups (at least 60 high and 60 low). The folds and halves keep their items_v2 values for the remaining problems; block balance of R and Rx may then break.
   Choice: ________________
2. **Q2.** The batch 4 result on Llama is exploratory and is not a threshold for Qwen. Does the team accept "key side" as a pass rule, or should Q2 be reported only? Choice: ________________
3. **Q3.** The batch 4 rule on Llama requires no sign. This document requires a negative sign for Qwen. Agreed? ________________

## Sign-off

| Name | Date | Signature or initials |
|---|---|---|
| Sahil | | |
| Abdel | | |
| Araz | | |
