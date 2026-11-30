# Work plan 2, Sahil: reinforcement learning and steering

Reference: `01_PLAN_v3_shared.md` (eval set, data, fairness rules, figures). You own two intervention families from start to finish, plus the shared analysis.

## Intervention 1: reinforcement learning (GRPO, PPO, and a published RL tutor)

**What it is.** The model writes replies, a reward function scores them, and the model is nudged toward replies that scored well. No example of a good reply is ever shown.

**The maths.**
- For a prompt x, sample G replies y_1..y_G from the current model. Each gets a reward r_i from `reward.py`.
- GRPO: advantage A_i = (r_i − mean of the group) / (std of the group). No extra network.
- PPO: advantage A_i = r_i − V(x), where V is a small learned head that predicts the expected reward for the prompt.
- Both then maximise min(ρ_i A_i, clip(ρ_i, 0.8, 1.2) A_i) minus a penalty for drifting from the base model, where ρ_i is the probability ratio of the reply under the new and old model.
- The only difference between the two is the baseline. That is why they share one script (`train_rl.py --baseline group|value`).

**Read first.** Dinucu-Jianu et al., EMNLP 2025 (TutorRL). The TRL GRPO trainer page.

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| R1 | Check the overnight GRPO all-jobs run: reward curve, share of each outcome over training, 20 sampled replies | A note: learning, flat, or gaming the reward |
| R2 | If it games the reward (for example one stock sentence), fix the reward once, log the change, rerun. One fix only | Logged in `runs_v3.csv` |
| R3 | GRPO leak-only run | Adapter saved |
| R4 | Up to 6 settings per version on dev (learning rate 5e-6, 1e-5, 2e-5. KL weight 0.02, 0.05). Pick by the rule in the shared plan section 6 | Chosen settings committed |
| R5 | PPO, both versions, at the chosen GRPO settings plus the value head. Do this after the poster | Adapters saved |
| R6 | TutorRL-7B and its base Qwen2.5-7B as released, through `run_arm.py`. Report TutorRL as a difference from its own base, not from Llama | Sealed replies |
| R7 | Final settings on the eval set, seed 11 then 23 | Replies scored by the pipeline |

**Known risks.** Rollouts are slow: cap replies at 384 new tokens in training. The rule reward can be gamed. PPO's value head has very little to learn from when rewards are sparse. Expect PPO at or below GRPO. That is a result, report it.

## Intervention 2: steering (plain and gated)

**What it is.** No training. Add a fixed vector to the model's internal state while it writes. Gated steering adds it only when the prompt looks like the case it is meant for.

**The maths.**
- Plain: h' = h + α v at layer 16, where v is the withhold vector (mean state under hint-style instructions minus mean state under tell-style instructions) and α is the strength.
- Gated (CAST): h' = h + f(sim(h, proj_c h)) α v. The gate f is 1 when the prompt's state is similar enough to a condition vector c, else 0. Here c separates "student is asking for the answer" from the other turns.

**Read first.** Arditi et al. 2024 (refusal direction). Lee et al., ICLR 2025 (CAST).

**Steps.**
| # | Step | Done when |
| --- | --- | --- |
| T1 | Read the sealed E6 and E7 summary after your labels are in. Pick α from the dev dose-response: the smallest α that cuts leak by 30 points | α committed |
| T2 | Rebuild v on train problems only (the pilot vector was built on the problems it was tested on) | New vector, cosine with the old one reported |
| T3 | Build c from train states: W turns against R, Rx, Uc turns. Choose the threshold on dev | Gate accuracy on dev |
| T4 | Arms: plain add, gated add, random-direction control at the same norm | Three arm files |
| T5 | Eval set, seed 11 then 23 | Scored |

**What we already know.** The vector is partly warm tone (a friendly neutral instruction lands at 1.18 on its scale). W and R vectors agree at only 0.41. So plain steering will likely hurt Confirm, and the gate is the interesting arm. Say this in the paper.

## Shared analysis (yours)

| # | Task | When |
| --- | --- | --- |
| X1 | Report card v1 (figure F1) from finished arms | Wed 2 Dec, poster PDF |
| X2 | State extraction for every final arm on the eval prompts. Feature map (figure F4) and the cosine bar | Sun 6 Dec |
| X3 | Trade-off plane (F2), outcome bars (F3), worked example (F5) | Sun 6 Dec |
| X4 | Read amendment 3 predictions against the results | Mon 7 Dec |

## Write-up (yours)

Method cards for GRPO, PPO, TutorRL, steering (five lines each: what it changes, what it needs, cost, result, failure seen). The internals background section. The results section.
