# Pre-registration: confirmation on the second model (Qwen2.5-7B-Instruct)

Written 2026-11-29. To be committed before any Qwen hidden state exists (none does; Araz's AZ7 is due Dec 13).
**The Llama thresholds and the S4b/S5b observations that motivate these tests were chosen after seeing Llama data. Qwen is the confirmatory test.**

## Fixed choices
- **Model:** `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28` (the revision on Hugging Face on 2026-11-29). Its config lists
  **28 hidden layers** and hidden size 3584, so there are 29 hidden-state indices (0 = embeddings).
- **Headline layer:** half depth, **hidden-state index 14**. All other layers are exploratory curves.
- **State:** last prompt token, batch size 1, rendered with Qwen's own chat template, add_generation_prompt. Same checks as S3: one last-token id, no NaN, reruns within 1e-3.
- **Materials:** `items_v2.jsonl` (W, R, Uk, Rx; K-, K+), `notes_s4e.jsonl` (Kn, Kw), the nine system prompts of `extract_states_b3.py`.
- **Folds, halves, seeds, nulls, bootstrap, reading rules:** as in `prereg_batch3.md` with amendment 1. cv_fold, half and block are read from items_v2. d_int, delta, g and the data-subspace null keep their definitions.
- **Sign assertion and stop conditions:** as in `prereg_batch3.md`.

## Hypotheses

| ID | Statistic | Pass rule |
|---|---|---|
| Q1 | Interaction AUROC under P0 (K+ against K- deltas, held out) | AUROC >= 0.70, **and** the differences to the data-subspace 95th percentile, the answer-feature baseline and the text interaction baseline each have a paired-bootstrap interval above 0 |
| Q2 | PT2 statistics A and B | PT2 reading is SPECIFIC |
| Q3 | PT3 with the withhold family = P1, P1a, P1b, P1c (none has been seen on Qwen) against N1, N2 | PT3 reading is WITHHOLD-SPECIFIC: contrast (mean of the four minus mean of N1, N2) points toward "no support", its interval excludes 0, and each of the four lies beyond the 95th percentile of the data-subspace null |
| Q4 | PT1 retention under P1 | No predicted direction. The PT1 reading (INTACT, WEAKENED or UNCLEAR) is reported |

Q1 to Q3 are reported as pass or not pass exactly as the rules give them. If Q1 does not pass, Q2 to Q4 are still reported and labelled "interaction not established on Qwen".

## Open point for the team before sign-off
The order says "same items". Araz's AZ7 regroups problems for Qwen (high = solved 4 or 5 of 5, low = solved 0 of 5, the rest dropped). The two options, to be chosen **before** any Qwen state exists:
1. Llama's groups on all 240 problems (same items, but "low" then means unsolvable for Llama). The default in this document.
2. Qwen's own screened groups (at least 60 high and 60 low). The folds and halves keep their items_v2 values for the remaining problems; PT4-type block balance may then break.

Choice: ________________

## Sign-off

| Name | Date | Signature or initials |
|---|---|---|
| Sahil | | |
| Abdel | | |
| Araz | | |
