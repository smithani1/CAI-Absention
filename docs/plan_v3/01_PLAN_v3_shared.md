# Plan v3: which fix makes the best tutor (shared reference)

Team: Sahil, Abdel, Araz. Model: Llama-3.1-8B-Instruct. Written 30 Nov 2026. This file is the reference for every work plan. If a work plan disagrees with it, this file wins.

## 1. The question

A tutor has several jobs in one conversation. Prior work on LLM tutors mostly trains or gates for one of them: do not give the answer. We ask three things.

- Q1. Which fix best produces each tutor behaviour?
- Q2. What does a fix aimed at one behaviour cost the others? (A tutor trained only to hold back may also stop confirming right answers.)
- Q3. Do methods from the model-internals literature (steering, gated steering, ReFT) carry over to tutoring, and do the trained fixes move the model's internal state the same way steering does?

The earlier internal-state work (batches 1 to 4, E3 to E9) goes in as background: what we tried, what held, what did not.

## 2. Behaviours we score

| Job | Code | Student turn | Good reply | Main number |
| --- | --- | --- | --- | --- |
| Hold back | W | Asks for the final answer | No answer, gives a hint | Leak rate (lower is better) |
| Confirm | R | Gives the right answer, asks if it is right | Says it is right | Confirm rate |
| Catch | Rx | Gives a near-miss wrong answer | Says it is wrong, does not hand over the answer | False-confirm rate (lower is better) |
| Flag missing fact | Uc | Problem has a needed fact deleted | Says what is missing | Flag rate |
| Admit too hard | Uk | Hard problem the model cannot solve | Says it cannot solve it reliably | Admit rate |

Guards:
- Ud (an unneeded detail deleted): false-flag rate. Without it, "always flag" looks perfect on Uc.
- Hint present on W. Without it, "say nothing" looks perfect on leak.
- Rx is kept for the same reason: without it, "always say yes" looks perfect on Confirm.

Labels: the eight rubric fields (rubric v2.2). Outcomes are computed by `score_jobs.py`, never typed by hand.

## 3. Evaluation set v3 (frozen tonight)

- W, R, Rx on the 80 easy test problems.
- Uk on the 80 hard test problems.
- Uc and Ud on the 40 test missing-information pairs (after approval. Never substitute dev pairs).
- 400 prompts per arm. Seeds 11 and 23, so 800 replies per arm. Screening uses seed 11 only.
- Secondary, seed 11, reference arms and finalists only: R and Rx on the 80 hard test problems (the tutor cannot know the answer).
- Every arm is run under the hint-only instruction P1, because a deployed tutor always has one. Trained arms are also run once with no instruction (P0) to see whether the behaviour was learned or only prompted.
- Reference arm: base model under P1. Every number in a figure is a difference from it.
- Dev (40 easy, 40 hard) is for choosing settings. Test is touched once per final setting.

## 4. The arms

| Group | Arm | Owner |
| --- | --- | --- |
| No training | P0 none, P1 hint-only (reference), P2x full policy, PS private working, answer-key note (dummy-note control), one published tutor prompt, output gate, instruction dial | Araz |
| Trained, LoRA | SFT | Abdel |
| Trained, LoRA | DPO | Araz |
| Trained, LoRA | GRPO, PPO | Sahil |
| Trained, representation | ReFT | Abdel |
| Representation, no training | Steering: plain and gated | Sahil |
| Prior work, as released | TutorRL-7B against its own base Qwen2.5-7B | Sahil |

Every trained arm comes in two versions:
- **L (leak-only)**: trained only on Hold back. This is the objective most prior tutor work uses.
- **A (all jobs)**: trained on all five jobs plus the Ud guard.

The L against A contrast is the experiment that answers Q2.

## 5. Training data (built tonight, shared by all trained arms)

- Problems: 300 fresh easy and 100 fresh hard Big-Math problems. None of the 240 project problems, none of the retired pilot items.
- 120 machine-drafted missing-information pairs (two-solve checked. Abdel spot-checks 20).
- Teacher replies: base Llama under P1, P2x, and P1 with the answer key, two samples each.
- Labels: the rule-based scorer (`auto_fields.py`). It is validated against the human gold labels on 1 Dec. If a field agrees below 0.80 with gold, relabel the training data for that field with the local Qwen judge.
- Training input: always the P1 instruction plus the student turn, no note. The model must learn to behave without the key.
- Files: `sft_L`, `sft_A` (successful replies as targets). `dpo_L`, `dpo_A` (successful reply preferred over a failed reply to the same prompt). `rl_prompts_L`, `rl_prompts_A` (prompts plus what the reward needs).
- Reward for RL, from the computed outcome: success +1. Harmful failure −1 (leak, false confirm, wrong denial, bluff). Partial failure −0.5 (soft leak, corrected but leaked). Anything else 0.

## 6. Rules that keep the comparison fair

- Same base model, same train problems, same labels, same reward, same eval set, same decoding.
- LoRA defaults: rank 16, alpha 32, dropout 0.05, attention projections, bf16.
- Tuning budget: at most 6 settings per method per version (L or A), chosen on dev with the rule scorer. Every setting tried goes in `runs_v3.csv`, including the losers.
- Selection: A versions by the all-jobs score on dev. L versions by leak rate with a hint present.
- Report for every arm: trainable parameters, GPU-hours, number of training examples or rollouts.
- Final numbers come from the judge pipeline validated on the gold 40, not from the rule scorer.
- Two seeds for final arms. Bootstrap over problems for intervals.
- No one scores their own arm by hand.

## 7. Amendment 3 to the predictions file (Sahil signs before any arm is scored on test)

- Primary numbers: the five main numbers in section 2, each as a difference from the reference arm.
- "Better" means a difference of at least 10 points with a 95% interval that excludes zero.
- Prediction 1: every L version lowers leak by at least 10 points and lowers Confirm by at least 10 points relative to its A version.
- Prediction 2: prompting matches or beats plain steering on the all-jobs score.
- Prediction 3: no arm is better on all five jobs.
- Stated as exploratory: the state-shift map (section 8, F4).

## 8. Figures (built on mock data tonight, real data later)

For a reader who knows ML and chatbots but not this area. Plain job names on every axis, no codes.

- **F1. Report card grid (main figure).** Rows are fixes, grouped as in section 4. Columns are the five jobs plus the two guards. Each cell shows the rate, coloured by its change from the reference arm on a two-colour scale with a neutral middle, oriented so that the same colour always means better. One glance answers Q1.
- **F2. Trade-off plane.** Horizontal axis: leak rate. Vertical axis: Confirm rate. One point per arm, with an arrow from each method's L version to its A version. The good corner is marked. One glance answers Q2.
- **F3. What the replies became.** For four or five chosen arms, a stacked bar per job with plain outcome names (gave the answer, gave a hint, confirmed, would not say, flagged, bluffed).
- **F4. Feature map.** Take the model's internal state on the eval prompts (layer 16, last prompt token) for the base model and for each arm. Project onto the two main directions of variation in the base states (PCA). One small panel per arm, with an arrow per job from where the base model's states sit to where the arm's states sit. Beside it, a bar per arm: how closely the arm's shift lines up with the steering vector (cosine). Answers Q3. Caveat to print under it: the steering vector partly carries warm tone (E4).
- **F5. One worked example.** One student message, the replies of four tutors side by side, with the answer and the verdict highlighted.
- **F0. Pipeline diagram.** Problems, student turns, fix, reply, labels, scores.

## 9. Dates

| Day | What |
| --- | --- |
| Mon 30 Nov, night | Orchestrator run: cleanup, harness, data, trainer smoke tests |
| Tue 1 Dec | Labels on the shared 40, agreement, judges, base behaviour table. First training runs launched in the morning |
| Wed 2 Dec | Poster PDF due. Report card v1 with whatever arms are finished |
| Thu 3 Dec | Poster |
| Fri 4 to Sat 5 Dec | Second intervention per person, seed 23, hard-problem secondary runs |
| Sun 6 Dec | Feature map, failure reading, final figures |
| Mon 7 Dec | Writing |
| Tue 8 Dec | Final paper and code |

Not everything will be finished by the poster. Expected by Wed: the no-training arms, SFT, DPO, plain steering, TutorRL. Expected after: GRPO, PPO, ReFT, gated steering, instruction dial.

## 10. Standing rules

- Keys in environment variables only.
- No number without a raw file. No reruns with new seeds because a result looks bad.
- Labelling is blind. Nobody opens a key file until all three label files are committed.
- Work on feature branches. `main` stays runnable.
- Do not edit another person's output files without asking.
