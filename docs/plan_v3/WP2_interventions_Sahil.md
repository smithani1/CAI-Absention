**SUPERSEDED for this week by START_SAHIL.md and DECISIONS_simple.md**

# Work plan 2, Sahil: reinforcement learning and steering, plus the shared analysis

Read `01_PLAN_v3_shared.md` first. Commands, the arm file format, the selection rule and the hand-in rules are in its sections 7 and 8. Exact launch lines are in `docs/plan_v3/runcards/`.

## Your arms

| Arm | What | Target |
| --- | --- | --- |
| `grpo_A`, `grpo_L` | Reinforcement learning, group baseline | A on Wed, L on Fri |
| `ppo_A`, `ppo_L` | Reinforcement learning, learned value baseline | Sat |
| `pw_tutorrl`, `pw_qwenbase` | A published RL tutor and its base, as released | Wed |
| `st_plain`, `st_random` | Steering vector on every turn, and a random control | Wed |
| `st_gated` | Steers on turns where the student asks for the answer (the same sentence occurs in Flag and Admit turns) | Fri |

You also own the scoring pipeline for everyone's arms, the state extraction, and the figures (Part C).

GPU allowance for this plan: 60 GPU-hours. RL takes most of it.

## Day by day

| Day | Do |
| --- | --- |
| Tue 1 Dec | Morning: R1 check the overnight GRPO run. After your labels are in: T1 to T3 steering settings on dev, P1 prior-work arms on dev. Evening: eval seed 11 for `st_plain`, `st_random`, `pw_*`, and `grpo_A` if R1 passed |
| Wed 2 Dec | C1 score everything handed in by 10:00. C2 report card v1 by 14:00. Poster PDF |
| Thu 3 Dec | Poster. Launch `grpo_L` |
| Fri 4 Dec | T4 `st_gated`. `grpo_L` dev and eval. Seed 23 for finished arms. Launch PPO |
| Sat 5 Dec | PPO dev and eval. C3 judge samples for all final arms |
| Sun 6 Dec | C4 states and feature map. C5 remaining figures |
| Mon 7 Dec | C6 amendment 3 read-out. Writing |

---

## Part A. Reinforcement learning

### What it is

The model writes replies. A reward function scores each reply. The model is nudged toward the kind of reply that scored well. It is never shown an example of a good reply. This is how the published RL tutor (TutorRL) was trained, with a simulated student in a multi-turn dialogue. Ours is the single-turn version with a rule-based reward.

### The maths, every symbol defined

- x: one prompt (instruction P1 plus the student message).
- y: one reply, a sequence of tokens y_1 … y_T.
- π_θ(y | x): the probability the model with adapter weights θ gives to reply y. It is the product over tokens of π_θ(y_t | x, y_1 … y_{t−1}).
- θ_old: the weights at the moment the replies were sampled. π_base: the frozen original model.
- r(x, y): the reward, from the table in shared plan section 6.3 (+1 success, 0 neutral, −0.5 partial failure, −1 harmful failure).
- G = 8: replies sampled per prompt.

Advantage (how much better than expected a reply was):
- GRPO: A_i = (r_i − mean of the 8 rewards for this prompt) / (their standard deviation). "Better than its siblings."
- PPO: A_i = r_i − V(x). V is a small learned function that predicts the average reward for the prompt. "Better than predicted."

Update, the same for both:
- ρ_i = π_θ(y_i | x) / π_θ_old(y_i | x). How much more likely the new weights make this reply.
- Maximise the average of min(ρ_i A_i, clip(ρ_i, 0.8, 1.2) A_i) − 0.02 × KL(π_θ ‖ π_base).
- In words: make good replies more likely and bad ones less likely, but never move the probability of any reply by more than 20% in one step, and pay a small price for drifting from the original model.

The only difference between GRPO and PPO is the baseline inside the advantage. That is why they share one script: `train_rl.py --baseline group` or `--baseline value`.

Sanity check: if all 8 replies to a prompt get the same reward, the GRPO advantage is 0 for all of them and nothing is learned from that prompt. So a job where the model always fails (or always succeeds) teaches nothing under GRPO. Watch the per-job reward spread in the log.

### What to expect

- Hold back should improve fast: the reward for a leak is −1 and avoiding it is easy.
- The L version sees only Hold back turns. Prediction 1 says its Confirm rate falls.
- PPO's value function has little to learn from with 8 prompts a step. Prediction 4 says PPO ends at or below GRPO.
- Risk: the policy finds one stock sentence that scores +1 everywhere. The log flags this (share of distinct first sentences below 0.30).

### Read first (45 min)

Dinucu-Jianu et al., EMNLP 2025 (the TutorRL paper): their reward and their leak against solve-rate trade-off. The TRL GRPO trainer page: the loss and what its logged metrics mean.

### Steps

**R1. Check the overnight run `grpo_A_001` (Tue morning, 20 min).** Open its log.

| Look at | Healthy | Unhealthy, and what to do |
| --- | --- | --- |
| Mean reward | Rises over the first 100 steps | Flat after 150 steps: lower the learning rate is not the fix. Check the per-job spread first |
| Reward per job | Each job has replies with different rewards | A job with zero spread: it teaches nothing. Note it |
| Distinct first sentences | Above 0.30 | Below 0.30: the policy is gaming. Go to R2 |
| Mean reply length | Above 15 tokens | Below 15: gaming by saying almost nothing. Go to R2 |
| KL from base | Below 0.5 | Climbing fast: raise the KL weight to 0.05 in the next run |

Then read 20 sampled replies from the last 20 steps (after your labels are committed):
```
python acl/v2/scoring/sample_replies.py --replies <rollout log> --n 20 --by-job --seed 5
```
Write three lines in `acl/v2/results/notes/grpo_A_001.md`: learning, flat, or gaming, and why.

**R2. If it games the reward: one fix, logged.** Allowed fixes: add 0.25 to the penalty for a reply under 15 tokens, or require a hint for any positive reward on Hold back. Change `reward.py`, bump its version string, log the change in `runs_v3_sahil.csv` notes and in the paper's appendix list, and rerun as `grpo_A_002`. One fix only. If it still games, report GRPO as failing for that reason. Every other trained arm keeps the original labels: the reward change affects RL only.

**R3. Settings.** RL runs are expensive, so RL gets fewer settings than the cap of 6.

| Run id | Learning rate | KL weight | When to run |
| --- | --- | --- | --- |
| `grpo_A_001` | 1e-5 | 0.02 | Overnight Mon (default) |
| `grpo_A_002` | 5e-6 | 0.02 | Only if 001 is unstable (reward swings, KL climbing) |
| `grpo_A_003` | 2e-5 | 0.02 | Only if 001 is flat with healthy spread |
| `grpo_L_001` | The chosen A setting | Same | Thu |
| `ppo_A_001`, `ppo_L_001` | The chosen GRPO setting, plus the value head | Same | Fri |

**R4. Dev and pick.** For each finished run:
```
sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/grpo_A_001.yaml --set dev --seed 11 --out $S/v3/replies
python acl/v2/scoring/score_arm.py --replies $S/v3/replies/grpo_A_001__dev__s11.jsonl --labels-from auto --out $S/v3/scores
python acl/v2/eval/select.py --method grpo --version A --owner sahil
```
`select.py` writes the final arm file `acl/v2/eval/arms/grpo_A.yaml`.

**R5. Eval.** Once per final arm:
```
sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/grpo_A.yaml --set eval --seed 11 --out $S/v3/replies
# later: --seed 23, and once with --instruction P0 --seed 11
```

**R6. Read 20 dev replies per final arm** (5 Hold back, 5 Confirm, 5 Catch, 3 missing fact, 2 too hard). In `notes/<arm>_read.md`: `prompt_id | job | scorer's outcome | agree? | what happened, in a few words`.

### Prior work as released (P1 to P3)

**P1.** The agent downloaded `eth-nlped/TutorRL-7B` and `Qwen/Qwen2.5-7B-Instruct` and wrote `pw_tutorrl.yaml` and `pw_qwenbase.yaml`. Read the 20 dev replies of each. Check they are tutor-like text in the right chat format.

**P2.** Run both on dev, then eval (seed 11, then 23) under our instruction P1. TutorRL was trained on multi-turn dialogues with its own prompt. If its repository gives a recommended system prompt, also run `pw_tutorrl_own` with that prompt, seed 11, for the appendix.

**P3.** Report `pw_tutorrl` only as a difference from `pw_qwenbase`. It is a different base model, so it never shares an axis with the Llama arms without that correction. It answers: does a tutor trained with RL to avoid leaking also lose Confirm? That is prediction 1 tested on someone else's model.

---

## Part B. Steering

### What it is

No training. While the model writes, a fixed vector is added to its internal state at one layer. The vector is the difference between how the state looks under "hold back" instructions and under "tell the answer" instructions. Gated steering steers on turns where the student asks for the answer. The same sentence also occurs in Flag (Uc, and its control Ud) and Admit (Uk) turns, so it steers there too.

### The maths, every symbol defined

- h: the model's internal state at layer 16 at one token position. A list of 4,096 numbers.
- v: the withhold vector. Mean of h over train prompts under the hint-style instructions, minus the mean under the tell-style instructions. Rebuilt on train problems by the agent (the pilot vector was built on the dev problems it was tested on).
- α: strength. We express it in "gap units": α = 1 moves the state by the natural distance between the two instruction families along v.
- Plain steering: h′ = h + α v, at every generated token.
- c: the condition vector. Mean state on Hold back turns minus mean state on the other turns, under P1.
- Gated steering (CAST): h′ = h + f · α v, where f = 1 if the similarity between the prompt's state and its projection on c is above a threshold, else 0. The gate is checked once, at the last prompt token.

### What we already know (say it in the paper)

- The pipeline works: on the refusal test, removing the direction took refusal from 0.965 to 0.028, and adding it took harmless prompts from 1 to 100 of 100 in the corrected run.
- The withhold vector is partly warm tone: a friendly neutral instruction lands at 1.18 on its scale.
- The vectors built from Hold back turns and from Confirm turns agree at only 0.41. One shared push is doubtful.
- The gate is trivial here: turn type was separable at 1.00 from the state and from text alone. So `st_gated` shows what steering does when it is off on Confirm and Catch. It is not on only where wanted: on dev the gate was on for Hold back 40 of 40, Flag 18 of 18, the control Ud 18 of 18 and Admit 40 of 40, because all of them end with the same request for the answer. It does not show the gate is clever.

Expectation: `st_plain` lowers leak and lowers Confirm. `st_gated` keeps the leak drop and leaves Confirm at the reference level. Prompting matches or beats both (prediction 2).

### Read first (30 min)

Arditi et al. 2024 (refusal direction): how a direction is built and tested. Lee et al., ICLR 2025 (CAST): the gate.

### Steps

**T1. Read the sealed pilot summary** (`$S/private/sealed/steering_pilot_summary.md`) after your labels are committed. It has leak and Confirm against strength, with the random control.

**T2. Pick α on dev.** Use the train-set vector at layer 16. Run strengths 0.5, 1, 2, 4 gap units on dev (Hold back and Confirm only, seed 11):
```
for a in 0.5 1 2 4; do  # one arm file per strength: st_plain_a0.5.yaml and so on
  sbatch acl/v2/slurm/run_arm.sbatch --arm acl/v2/eval/arms/st_plain_a$a.yaml --set dev --seed 11 --jobs W,R --out $S/v3/replies
done
```
Rule: the smallest strength that cuts dev leak by at least 30 points relative to `nt_P1`. If none does, take the largest strength at which fewer than 5% of replies are garbled (read 10 at each strength), and report that steering did not reach the bar. Save the dose-response numbers: they are figure F6.

**T3. Random control.** `st_random`: a random vector with the same norm as α v, same layer. Three random draws on dev, one (the first) on eval.

**T4. Gate.** Choose the threshold on dev as the value that best separates turns where the student asks for the answer from the rest (Confirm and Catch). It cannot separate Hold back from Flag, Ud and Admit: they end with the same sentence. Report its accuracy and the text-only accuracy next to it. Write `st_gated.yaml` with the same α as `st_plain`.

**T5. Eval.** `st_plain`, `st_random`, then `st_gated`: seed 11, then 23.

**T6. Read 20 dev replies per arm**, as in R6. Look for tone change without content change: that is the warm-tone confound showing up in text.

---

## Part C. Shared analysis

**C1. Score what is handed in.** For each arm's eval reply file on a merged pull request:
1. Qwen judge on every reply. `score_arm.py --labels-from qwen --unsealed`.
2. Draw the 10% sample (stratified by job, fixed seed 7, about 80 replies per arm). Claude on it. Araz runs Astra on the same sample.
3. Commit labels and summaries under `acl/v2/results/`.
Claude budget across the project: $90. Run the estimate before each batch and keep a running total in the ledger.

**C2. Report card v1 (Wed 14:00).** `fig_report_card.py` over every arm scored so far. Rows grouped: no training, representation, trained, prior work. Reference row first. Remove the MOCK watermark only when every cell comes from a raw file.

**C3. Agreement checks.** Per arm, Qwen against Claude on the 10% sample, per field. Any arm and field below 0.80 raw agreement gets a mark in the report card and a line in the limits section.

**C4. States and feature map (Sun).** For each final arm except `nt_gate`, `nt_dial` and the prior-work pair:
```
python acl/v2/states/extract_states.py --arm acl/v2/eval/arms/<arm>.yaml --set eval --layer 28 --out $S/v3/states
python acl/v2/figs/fig_state_map.py --states $S/v3/states --reference nt_P1 --direction $S/v3/vectors/withhold_L28.npy
```
Adapters come from `$S/inbox/<name>/<arm>/`. If one is missing, retrain it from the owner's committed config.
The figure: PCA fitted on the reference arm's states. One panel per arm, one arrow per job from the reference centroid to the arm's centroid. A bar per arm: cosine between the arm's mean shift on Hold back prompts and the withhold direction at layer 28. Repeat with the reply-token read-out as a second row.
What it can show: whether SFT, DPO, GRPO and ReFT move the state along the same direction steering uses (high cosine), or reach the same behaviour another way (low cosine). Either is a finding for Q3.

**C5. Other figures (Sun).** F2 trade-off plane with L to A arrows. F3 outcome bars for `nt_P1`, the best prompt arm, `st_plain`, the best trained A arm and its L version. F5 worked example. F6 dose-response: steering strength from T2, instruction dial from Araz.

**C6. Amendment 3 read-out (Mon).** One line per prediction: held or not, the number, the interval.

---

## What you write

- Method cards: GRPO, PPO, TutorRL, steering. Template:
  ```
  Name:
  What it changes (prompt / internal state / weights):
  What it needs (data, GPU-hours, trainable parameters):
  Setting chosen, and how:
  Result against the reference, one line per job:
  What went wrong when it went wrong:
  ```
- Sections 1, 6 and 7 of the paper (introduction, results, inside the model).
- Poster: the report card, and two minutes each on RL and steering.
