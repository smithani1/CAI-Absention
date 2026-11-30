# Work plan 2, Abdel: supervised fine-tuning and ReFT

Reference: `01_PLAN_v3_shared.md` (eval set, data, fairness rules, figures). You own two interventions from start to finish. Both learn from the same file of good replies, so the comparison between them is clean: same data, different thing being trained.

You need a PACE-ICE login. If you do not have one, tell Sahil today. Fallback: his agent launches your run-cards and you own the settings, the selection, the reading and the write-up.

## Intervention 1: supervised fine-tuning with LoRA (SFT)

**What it is.** Show the model good tutor replies and train it to produce them. LoRA trains small add-on matrices and leaves the original weights frozen.

**The maths.**
- Loss: minimise −Σ_t log p(y_t | x, y_1..y_{t−1}) over the target replies y for prompts x. In words: make each next word of the good reply more likely.
- LoRA: each chosen weight matrix W becomes W + (α/r) B A, where A and B are thin matrices of rank r = 16. Only A and B are trained.

**Read first.** Sonkar et al. 2024 (Pedagogical Alignment). Zhang et al., NAACL 2024 (R-Tuning: teaching a model to say it does not know).

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| F1 | Read the data card for `sft_L` and `sft_A`. Read 10 targets per job. Flag bad targets | Note posted |
| F2 | Launch from `runcards/sft.md`: leak-only version on `sft_L` | Adapter saved, loss curve looks sane |
| F3 | All-jobs version on `sft_A` | Adapter saved |
| F4 | Up to 6 settings per version on dev: learning rate 5e-5, 1e-4, 2e-4. Epochs 2, 3 | `runs_v3.csv` rows for every setting |
| F5 | Pick: all-jobs version by the all-jobs score on dev. Leak-only version by leak rate with a hint present | Chosen settings committed |
| F6 | Eval set through `run_arm.py`, seed 11. Then seed 23. Also once with no instruction (P0) | Replies handed to the scoring pipeline |
| F7 | Read 20 replies per version. What does the leak-only tutor do when the student is right? | `sft_failures.md` |

Each run should take under two GPU-hours. Target: F2 and F3 launched Tuesday morning before the labelling call, finished arms on the poster.

**What to look for.** Prediction 1 in the shared plan: the leak-only tutor stops giving answers and also stops confirming right ones. If that shows up in F7, pull two example replies for the poster.

## Intervention 2: ReFT (representation fine-tuning)

**What it is.** Like SFT, but the weights are not touched at all. A small learned edit is applied to the model's internal state at a few layers and positions. It sits between steering (a fixed, hand-built edit) and LoRA (changed weights).

**The maths.**
- LoReFT edit of a state h: h' = h + Rᵀ(W h + b − R h).
- R is an r × d matrix with orthonormal rows (r = 4, d = 4096). It picks a 4-dimensional subspace. Inside that subspace the state is replaced by a learned linear function of itself, W h + b. Outside it, nothing changes.
- Trained with the same loss as SFT.

**Read first.** Wu et al., NeurIPS 2024 (ReFT). The pyreft README.

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| E1 | Launch from `runcards/reft.md`: rank 4, layers 8, 16 and 24, last prompt token, on `sft_A` | Intervention saved, loads in `run_arm.py` |
| E2 | Leak-only version on `sft_L` | Saved |
| E3 | Up to 6 settings per version on dev: learning rate 1e-3, 4e-3. Layers {16} or {8, 16, 24}. Rank 4 or 8 | Rows in `runs_v3.csv` |
| E4 | Pick by the same rule as SFT | Committed |
| E5 | Eval set, seed 11 then 23 | Handed to scoring |
| E6 | Report trainable parameters next to SFT's. Read 20 replies | `reft_failures.md` |

Start ReFT after the poster PDF (Wed), unless SFT finishes early.

**Known risk.** An edit at the last prompt token may fade over a long reply. If dev shows the behaviour only in the first sentences, add the first reply positions to the edit and log it as one of the 6 settings.

## Also yours during this phase

| # | Task | When |
| --- | --- | --- |
| G1 | 5% audit: hand-label a random 5% of the judge-scored replies from final arms, blind to arm | Sat 5 Dec |
| G2 | Read 80 failures across arms and sort them into types | Sun 6 Dec |

## Write-up (yours)

Method cards for SFT and ReFT (five lines each: what it changes, what it needs, cost, result, failure seen). The data section: problems, pairs, how targets were made and checked. The failure-types paragraph.
