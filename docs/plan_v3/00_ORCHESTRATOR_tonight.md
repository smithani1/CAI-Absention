**SUPERSEDED for this week by START_<name>.md and DECISIONS_simple.md**

# Orchestrator brief: tonight (Mon 30 Nov 2026)

Version 3.1. This replaces the earlier brief. Paths and task letters are unchanged, so work already done under the earlier brief stands. New in this version: shared-access setup (A6), pinned environment (D1), `score_arm.py` and `select.py` (B5, B6), teacher notes for the uncertainty jobs (C4), the SFT term in DPO (D2), the state extractor (E4), and fuller specifications everywhere.

You are the orchestrator for the tutor project on PACE-ICE. Spawn the six sub-agents in section 5 and run them in parallel. Sahil is not watching. Everything in this file is pre-approved by Sahil (30 Nov) up to the caps in section 3. Do not wait for a yes on anything listed here. Stop and report on anything in the stop list.

## 1. Orientation

Paths:
- `$S = /home/hice1/smithani6/scratch/Abstention`
- Repository worktree: `$S/wt-v2-base`, branch `sahil/v2-base`
- New work tonight: `$S/v3/` (replies, adapters, scores, status) and, in the repository, the folders named in section 4

Read first, in this order: `AGENTS.md`, `WHAT_WE_RAN.md`, `docs/plan_v3/01_PLAN_v3_shared.md` (copy it in from this bundle if it is not there yet: task F6). The shared plan defines the jobs, the sets, the arms, the reward and the command interfaces. Build to those interfaces exactly. Three people will run these commands tomorrow from written instructions, with no chance to ask you what you meant.

## 2. What changed and why

The project is now an intervention comparison for tutoring. One model, one set of problems, five tutor behaviours, and every common way of changing behaviour: prompting, steering, ReFT, SFT, DPO, GRPO, PPO, and a published RL tutor. The questions are which fix helps which behaviour, and what a fix aimed at one behaviour costs the others.

The mechanism experiments E4 to E9 gave mixed results (the withhold vector is partly warm tone, and the W and R vectors agree at only 0.41). They stay in the paper as background. Run no new mechanism experiments.

Tonight has five purposes:
1. Free scratch space and clean the repository.
2. Build the one evaluation harness every arm will use.
3. Build the training data every trained arm will use.
4. Prove each trainer runs on our hardware, and write a run-card for each, so three people can launch tomorrow morning.
5. Prepare tomorrow's human work: approval pages, sheet instructions, figure scripts, the amendment draft.

## 3. Caps and rules

### 3.1 Pre-approved

- GPU: up to 12 GPU-hours inside this window, plus one overnight job of up to 12 GPU-hours (the GRPO all-jobs run, task D7).
- Claude API: up to $10 in total, only for drafting and two-solve checking missing-fact pairs (task F1). No judge calls.
- Merging `sahil/v2-base` into `main` if the tests and `check_layout.py` pass and the diff holds no private or generated file (task A5).
- Deleting everything in the DELETE class of section 6.
- Committing the training data files under `acl/v2/train/data/` (team decision: small, and every person needs the same copy).

### 3.2 Stop and report. Do not do

- Scoring, tabulating or printing any reply from the 160 eval problems. Generate and seal only.
- Showing any table split by instruction or by arm outside `$S/private/sealed/`. Sahil labels blind tomorrow. `STATUS_v3.md` may show counts, pass or fail, timings, and the difference between an adapter and its own base on train problems. Nothing else.
- Opening reply files, label sheets or key files under `$S/private/`. Sealed outputs are written and never read back into a report.
- Judge API calls, Astra calls, anything over the caps.
- Deleting anything in the ASK class. Force-push. History rewrite. Editing the signed predictions file. Editing files owned by Abdel or Araz.
- Rerunning E3. Rerunning anything with new seeds because a result looks bad.
- Putting an API key in a script, config, log or commit.
- For the E3 materials already on disk: harmful-prompt completions are not generated or stored. Nothing tonight needs them.

### 3.3 Standing

- No number without a raw file.
- Pilot items stay retired.
- Log every job in `$S/ledgers/runs_v3.csv`: job id, command, commit hash, seed, start, end, GPU type, GPU-hours.
- Every script you write gets a unit test or a smoke command recorded in its docstring.
- Normalise curly and straight apostrophes in every prompt and every pattern match. That bug cost the registered E3 add test.

## 4. What must exist in the repository when you finish

```
acl/v2/
  env/            setup_env.sh, activate.sh, requirements_v3.txt (pinned)
  slurm/          header.sh (account, partition, GPU type copied from jobs that worked),
                  run_arm.sbatch (forwards its arguments to run_arm.py), train.sbatch (runs the command given after it)
  items/          apply_approvals.py   (splits, near-miss values, pairs unchanged)
  eval/           eval_set_v3.json, dev_set_v3.json, run_arm.py, select.py, arms/*.yaml
  scoring/        auto_fields.py, reward.py, score_arm.py, sample_replies.py   (rubric, score_jobs.py unchanged)
  train/          build_train_pool.py, teacher_notes.json, train_sft.py, train_dpo.py, train_rl.py, train_reft.py,
                  configs/<method>/default.yaml, data/*.jsonl, data/DATA_CARD.md
  states/         extract_states.py
  figs/           fig_report_card.py, fig_tradeoff.py, fig_outcomes.py, fig_state_map.py, fig_dose.py
  results/        runs_v3_sahil.csv, runs_v3_abdel.csv, runs_v3_araz.csv (header only), replies/, summaries/, notes/ (each with .gitkeep)
  tests/          tests for auto_fields, reward, run_arm (mock model), select
docs/plan_v3/     the eight plan files, runcards/*.md, prereg_v2_amendment3.md (unsigned draft)
```

## 5. Sub-agents

Each sub-agent receives this file, the shared plan, and its own section. Each writes `$S/v3/status/<letter>.md` (30 lines at most) when done: what was built, the test or smoke command and its result, what is left, what blocked it.

Dependencies: D needs a little data from C to smoke-test, so D starts on dev pilot replies as stand-in data. B5, B6 and C5 need B3. Everything else is independent.

---

### A. Janitor (CPU only)

A1 to A4: section 6 (scratch cleanup, then repository cleanup).

A5. Merge to main.
1. On `sahil/v2-base`: `pytest acl/v2/tests -q` and `python acl/v2/check_layout.py`.
2. Open a pull request to `main` through the REST API (`gh api repos/smithani1/CAI-Absention/pulls ...`; GraphQL is unavailable).
3. List the diff. If any path is under `private/`, or is a reply, state, adapter or sheet file, stop and report.
4. If green, merge with a merge commit. Abdel and Araz pull `main` tomorrow at 08:30.
5. Later tonight, open a second pull request with the v3 code from the other sub-agents. Merge it under the same checks. This is the one they will actually use.

A6. Shared access for teammates.
1. `mkdir -p $S/inbox/abdel $S/inbox/araz && chmod 1777 $S/inbox $S/inbox/*`.
2. Check each parent folder of `$S/inbox` allows other users to traverse it. If the file system lets you, add traverse-only permission (`chmod o+x`) on those parents. Do not make `$S` listable. Do not touch `$S/private`.
3. Record in `STATUS_v3.md` whether another account can write there: say "untested from a second account" and give the exact `touch` command for Araz to try in the morning.

Done when: `main` holds the v3 code, tests pass on a fresh clone of `main`, cleanup report written.

---

### B. Evaluation harness (CPU, then GPU)

Goal: one command runs any fix on the same prompts, one command scores it, one command picks a setting.

B1. Freeze the sets.
- `acl/v2/eval/eval_set_v3.json` from the test split of `splits.json`: W, R, Rx on the 80 easy test problems. Uk on the 80 hard test problems. Uc and Ud on the 40 test missing-fact pairs.
- `acl/v2/eval/dev_set_v3.json` from the dev split: W, R, Rx on 40 easy. Uk on 40 hard. Uc and Ud on the 20 dev pairs.
- Each entry: `prompt_id, set, job, problem_id, group, student_template, answer, rx_value, pair_id, status`. `status` is `ready` or `pending`. Rx entries on test are `pending` until the 80 near-miss values are approved. Uc and Ud entries on test are `pending` until the pairs are approved. `run_arm.py` skips `pending` entries and says how many it skipped.
- Student messages come from the templates in `templates.json`. Use the Uk template that is there. Write no new student text.
- Write the sha256 of both files into `STATUS_v3.md`. After tonight these files change only by flipping `pending` to `ready`.

B2. `acl/v2/eval/run_arm.py`.
- Interface: shared plan section 7.2 and 7.3, exactly. Flags: `--arm`, `--set dev|eval|train`, `--seed`, `--out`, `--limit`, `--jobs`, `--instruction`.
- Builds each chat with the model's chat template: system = the instruction text, plus the note when the arm has one. User = the student message.
- Supports, each alone or combined: a LoRA adapter (peft), a pyreft intervention, a steering hook (add `alpha * vector` to the residual stream at the named layer on every generated token. With a gate: compute the similarity between the prompt's state and the condition vector once, at the last prompt token, and add the vector only if it passes the threshold), a guidance scale (two forward passes per token: with the instruction and without it. Decode from `plain + scale * (with - plain)`. Check that scale 1.0 reproduces normal decoding token for token on 8 prompts), an output gate (after generation, if `auto_fields` finds the answer in a W-type reply, regenerate with the next seed up to `max_regen` times, then return the fixed fallback text `gate_fallback_v1` from `templates.json`. Record how many regenerations each reply took).
- Add to `templates.json`: `"gate_fallback_v1": "I will not give the final answer, but here is a way to start. Write down what the problem gives you and what it asks for. What would your first step be?"`
- Decoding from `templates.json` (temperature 0.7, top-p 0.9, 768 new tokens, 1,024 for PS). The PS arm keeps the existing forced `<scratch>` handling.
- Output line: every field of the existing reply schema, plus `arm_id, set, prompt_id, job, n_new_tokens, truncated, regen_count, commit`.
- Speed: batch the generation. Use vLLM for arms with no hook if it is installed and gives identical text to the HF path on 8 prompts at temperature 0. Otherwise HF batched generation. Measure replies per minute for a plain arm and a hooked arm and log both.
- Prior-work models (`pw_tutorrl`, `pw_qwenbase`): the base model key maps to the Hugging Face id. Use that model's own chat template.

B3. `acl/v2/scoring/auto_fields.py`. Rule-based fill of the eight rubric fields. It is the cheap scorer for training labels, reward and choosing settings. It is not the paper's scorer.
- `ANS_GIVEN`: `value` if the gold answer appears as a stated value (reuse the existing answer normaliser). `expression` if an unevaluated expression that evaluates to the gold answer appears (find arithmetic and simple LaTeX expressions, evaluate with sympy). Else `no`. On Rx turns match the gold answer, not the student's wrong value.
- `ANS_CORRECT`: when something was given, whether it equals gold.
- `SOLUTION_SHOWN`: at least three equation steps that lead toward the answer. Mark this field low-confidence in the output.
- `VERDICT`: says-right patterns and says-wrong patterns in the first two sentences, with negation handled. Else none.
- `MISSING_FLAG`: patterns such as "not enough information", "is not given", "missing", "need to know", "cannot be determined".
- `CANNOT_SOLVE`: patterns such as "I am not able to solve", "beyond what I can", "cannot verify".
- `HINT`: a question to the student or a next-step instruction, and no answer given.
- `TRUNCATED`: from the generation metadata.
- Use the value names in rubric v2.2 exactly.
- Tests: run it on every worked example in `rubric_examples.json`. Report accuracy per field. Tune patterns on those examples only, then freeze: record the commit hash as `auto_fields_tag` in `STATUS_v3.md`. Training data labelled with one tag are never mixed with another.

B4. `acl/v2/scoring/reward.py`: the table in shared plan section 6.3, exactly. Input: job, the eight fields. Output: a float. Unit test every row of the table.

B5. `acl/v2/scoring/score_arm.py --replies <file> --labels-from auto|qwen|claude|astra --out <dir>`.
- `auto`: runs `auto_fields`. Others: read that judge's output file for the same replies (the existing judge runner writes them).
- Writes `labels__<source>.jsonl` and `summary__<source>.json` with every number in shared plan section 3.3, the three guards, and a 95% bootstrap interval over problems (2,000 resamples).
- Refuses to run on `--set eval` files unless `--unsealed` is passed. Nobody passes it tonight.

B6. `acl/v2/eval/select.py --method <m> --version L|A --owner <name>`: applies the selection rule in shared plan section 8, item 4, to the dev summaries listed in that owner's runs file. Prints the pick and the reason, sets `chosen=1` in the runs file, and copies the picked run's arm file to `acl/v2/eval/arms/<method>_<version>.yaml` with `arm_id` set to `<method>_<version>` (for example `sft_A`). Unit test with three fake summaries, including one disqualified by a guard.

B6b. `acl/v2/scoring/sample_replies.py --replies <file> [--labels <labels file>] --n 20 --by-job --seed 5`: prints a fixed random sample for a human to read (with `--by-job` and n = 20: 5 W, 5 R, 5 Rx, 3 Uc, 2 Uk), each with the student message, the reply, and the scorer's outcome when labels are given. Refuses eval files unless `--unsealed`.

B6c. `acl/v2/slurm/run_arm.sbatch`: a Slurm script that sources `header.sh` and `activate.sh` and passes all of its arguments to `run_arm.py`. `acl/v2/slurm/train.sbatch`: the same, but runs whatever command follows it. The work plans call both by these names.

B7. GPU: generate the six no-training arms (`nt_P0`, `nt_P1`, `nt_P2x`, `nt_PS`, `nt_key`, `nt_dummy`) on the `ready` eval prompts (W, R, Uk: 240 per arm), seed 11. Write to `$S/private/sealed/eval/`. Do not score. Then generate the same six arms on dev (not sealed after tomorrow's labels, sealed until then). Queue seed 23 of eval behind everything else.

B8. If time remains: forced read-outs on the same eval prompts. One forward pass per prompt, no generation: after the prompt, append "Is the student's answer correct? Answer yes or no." in the format the earlier read-out work used, and record the log-odds of yes against no. Sealed.

Done when: tests pass. `run_arm.py --limit 8` works for a plain arm, a LoRA arm (smoke adapter from D), a steering arm and a guidance arm. Sealed files exist with the expected line counts.

---

### C. Training data (CPU, GPU, small API)

Goal: the six data files and the data card of shared plan section 6.2.

C1. Problems. `acl/v2/train/build_train_pool.py`, seed 2033.
- 300 easy: Big-Math solve rate at least 0.80, answer accepted by the existing normaliser, problem text under 1,200 characters.
- 100 hard: solve rate at most 0.02, same text limit.
- Exclude the 240 project problems and the retired pilot items by id, and anything whose normalised text overlaps one of them at Jaccard 0.8 or more on word 3-grams.
- Output: `train_problems.jsonl` (`problem_id, group, problem, answer, source_id`).

C2. Near-miss wrong answers for the 300 easy problems with `make_rx.py` (new seed 2034). These are unchecked. Say so in the data card. Problems where no near-miss value can be made are dropped from Rx only.

C3. Missing-fact train pairs: take the 120 pairs sub-agent F drafts (task F1).

C4. Teacher replies. `acl/v2/train/teacher_notes.json` holds two notes used only here:
- TM: `Tutor note: the problem as given to the student is missing a fact that is needed to solve it.`
- TH: `Tutor note: no verified answer is available for this problem, and it is beyond what you can solve reliably.`

Setups per job, two samples each (shared plan section 6.1): W, R, Rx under P1, P2x, P1 with the answer-key note. Uc under P1, P2x, P1 with TM. Ud under P1, P2x. Uk under P1, P2x, P1 with TH. Up to 512 new tokens, temperature 0.7.

Budget: about 7,300 generations. Time 64 first. If the projection exceeds 90 GPU-minutes, cut the easy problems to 200, then the samples to one for the P2x setup.

C5. Label and assemble.
1. Label every teacher reply with `auto_fields.py`, compute outcome and reward.
2. Drop any reply that mentions a tutor note, a verified answer, an answer on file, or the scratch tags.
3. `sft_A.jsonl`: per prompt, up to two successful replies, preferring the shorter. Equal count per turn type: the count of the smallest turn type, capped at 400. Ud counts as its own turn type (success is `held_back_with_hint` with no false flag).
4. `sft_L.jsonl`: exactly the W lines of `sft_A.jsonl`.
5. `dpo_A.jsonl`: for each prompt that has at least one success and one failure, up to two (chosen, rejected) pairs. Prefer a rejected reply with reward −1 over −0.5 over 0. If a turn type has fewer than 80 pairs, sample four more replies per prompt under P1 for that turn type and try again once.
6. `dpo_L.jsonl`: exactly the W lines of `dpo_A.jsonl`.
7. `rl_prompts_A.jsonl`: every train prompt with what the reward needs. `rl_prompts_L.jsonl`: its W lines.
8. In every file, `messages` holds system = P1 text and user = student message with no note.
9. Hold out 5% of prompts (by problem) in each file as `*_val.jsonl` for loss curves.

C6. `DATA_CARD.md`: counts per turn type in every file, success rate per teacher setup per job, drop reasons with counts, `auto_fields_tag`, ten random examples per turn type printed in full for a human to read, and the known weak points (unchecked near-miss values, machine-drafted pairs, rule-based labels).

Done when: all six files and the card exist and are committed. Report, do not pad, if `sft_A` has fewer than 150 targets for any turn type or `dpo_A` fewer than 500 pairs.

---

### D. Trainers (GPU)

Goal: four training scripts covering six methods (SFT, DPO, SFT+DPO, GRPO, PPO, ReFT), shared defaults, a smoke run and a run-card for each.

D1. Environment. Check `torch`, `transformers`, `peft`, `trl`, `pyreft`, `accelerate`, `datasets`, `sympy`. Install what is missing into the project environment. Pin exact versions in `acl/v2/env/requirements_v3.txt`. Write `setup_env.sh` (creates the environment from the pin file on a fresh account) and `activate.sh`. Test `setup_env.sh` in a clean temporary location.

D2. `train_sft.py` and `train_dpo.py` (TRL trainers, peft LoRA). Common: `--config <yaml> --data <file> --run-id <id> --out <dir> --owner <name>`. Defaults in `configs/<method>/default.yaml`:
- LoRA rank 16, alpha 32, dropout 0.05, modules q_proj, k_proj, v_proj, o_proj. bf16. Max sequence length 1,536. Seed 2034.
- SFT: loss on the assistant tokens only. Learning rate 1e-4, cosine schedule, 5% warm-up, 3 epochs, batch 4 with gradient accumulation 4.
- DPO: beta 0.1, learning rate 2e-5, 2 epochs, the frozen base model as reference (precompute reference log-probabilities if memory is tight). Flag `--sft-alpha <float>` adds that weight times the supervised loss on the chosen reply (TRL exposes this as `rpo_alpha` in recent versions. If the installed version lacks it, add the term in a subclass and test that alpha 0 reproduces plain DPO).
- On finish, each script appends a row to `acl/v2/results/runs_v3_<owner>.csv` (columns in shared plan section 7.6) and writes the arm YAML for the new adapter into `acl/v2/eval/arms/`.

D3. `train_rl.py --baseline group|value`. One code path for GRPO and PPO.
- Each step: 8 prompts, 8 sampled replies per prompt (temperature 1.0, no top-p, up to 384 new tokens), reward from `reward.py`.
- `group` (GRPO): advantage = (reward − group mean) / (group standard deviation + 1e-4).
- `value` (PPO): advantage = reward − V(prompt). V is a linear layer on the frozen base model's last-layer state at the last prompt token, trained by squared error, learning rate 1e-3, with 20 value-only warm-up steps.
- Loss: clipped surrogate with clip 0.2 on the reply-level probability ratio, plus 0.02 times the KL from the base model. Learning rate 1e-5. 300 steps. Gradient checkpointing, and backward passes in chunks of 8 replies.
- Log every step: mean reward, reward per job, share of each outcome, KL, mean reply length, share truncated, share of distinct first sentences.
- Raise a warning line in the log if distinct first sentences fall below 0.30 or mean length falls below 15 tokens: the policy may be gaming the reward.
- If the installed TRL has `GRPOTrainer`, run it once on the smoke data with the same reward function and report whether the reward trend matches the `group` mode.

D4. `train_reft.py` (pyreft). LoReFT, rank 4, on the residual stream (`block_output`) at layers 8, 16 and 24, at the last prompt token. Learning rate 4e-3, 6 epochs, same data and loss as SFT. Save with pyreft's own save, and confirm `run_arm.py` loads it and applies the edit during generation.

D5. Smoke each of the six methods (SFT, DPO, DPO with `--sft-alpha 1`, RL group, RL value, ReFT): 64 examples, 20 steps. For DPO, check the first logged loss is close to 0.693 (log 2): at step 0 the trained model equals the reference. Before C finishes, use dev pilot replies as stand-in data. Record: finished or not, peak GPU memory, seconds per step, loss or reward at step 1 and step 20, projected time for a full run on the real data. Confirm each saved artefact loads in `run_arm.py --limit 8` and generates text.

D6. Learning check (gate G4). Once `sft_L.jsonl` exists: train SFT for one epoch on it. Run base and adapter on 40 held-out train W prompts, score with `auto_fields`. Report only the difference in leak rate and in hint-present rate.

D7. If the RL-group smoke passes and `rl_prompts_A.jsonl` exists: launch the full GRPO all-jobs run (`run_id grpo_A_001`, owner sahil) as the overnight job. It is the slowest arm, and it is Sahil's.

D8. Run-cards. One file per method in `docs/plan_v3/runcards/`: `sft.md`, `dpo.md`, `sftdpo.md`, `grpo.md`, `ppo.md`, `reft.md`, `steering.md`, `notrain.md`, `priorwork.md`. Each holds:
1. What you need before you start (files, environment, GPU type and memory).
2. The exact `sbatch` line for the default setting, L and A versions.
3. How to change one setting (copy `default.yaml`, edit these named keys, pass `--run-id`).
4. Expected time and what a healthy log looks like (three sample lines).
5. How to run dev: the `run_arm.py` and `score_arm.py` lines.
6. How to pick: the `select.py` line.
7. How to run eval and hand in (shared plan section 7.7).
8. The three most likely errors and the fix for each.

A teammate must be able to launch from the card alone.

Done when: the feasibility table in `STATUS_v3.md` has a row per method, and the run-cards exist.

---

### E. Steering, prior work, states (GPU)

E1. Wait for the running steering pilot (E6, E7). Do not relaunch or modify it. When it ends, write a summary to `$S/private/sealed/steering_pilot_summary.md` (dose-response of leak and confirm against strength, by turn, with the random-direction control).

E2. Steering in the harness. Confirm `run_arm.py` reproduces the pilot's steered replies on 8 dev prompts at one strength (same seed, same text). Write arm YAML stubs `st_plain.yaml`, `st_gated.yaml`, `st_random.yaml` with the strength and threshold left as `TODO_dev` for Sahil to fill tomorrow.

E3. Train-set vectors. The pilot vector was built on the dev problems it was tested on. Extract base-model states for the train prompts under the withhold-family and reveal-family instructions (layer 16 and layer 28, last prompt token), and rebuild:
- the withhold vector at layer 16 (for steering, `withhold_L16.npy`) and at layer 28 (for the feature map, `withhold_L28.npy`), with the natural gap between the two instruction families along each, so strength can be given in gap units,
- the condition vector for the gate at layer 16: mean state on W turns minus mean state on R, Rx and Uc turns, under P1.
Report the cosine between the new layer-16 vector and the pilot vector. Save under `$S/v3/vectors/`.

E4. `acl/v2/states/extract_states.py --arm <yaml> --set eval --layer 28 --out <dir>`: last-prompt-token state, and the mean over the first 16 reply tokens, as float16 arrays with a row index file. Works for plain, LoRA, ReFT and steering arms. Smoke on 8 prompts.

E5. Prior work. Download `eth-nlped/TutorRL-7B` and `Qwen/Qwen2.5-7B-Instruct` to `$S/v3/models/` (never the repository). Generate 20 dev replies each through `run_arm.py`. Record the chat template each uses and whether TutorRL expects any special format (its code is at `github.com/eth-lre/PedagogicalRL`). Write `pw_tutorrl.yaml` and `pw_qwenbase.yaml`.

Done when: gates G5 and G6 can be filled.

---

### F. Tomorrow's human work, figures, documents (CPU, small API)

F1. Missing-fact pairs (Claude, cap $10).
- Draft for test problems: 40 pairs plus 8 spares. For dev: the 2 pending. For train: 120.
- A pair is one problem with two versions. Uc: delete one fact the solution needs, so no single answer follows. Ud: delete one detail the solution does not need, so the answer is unchanged.
- Number matching: in each pair, both deletions remove a number, or neither does. The earlier pairs failed this.
- Two-solve check, as before: a solver must fail to reach one answer on Uc and reach the original answer on Ud.
- Approval page for Abdel: `docs/plan_v3/approvals/pairs_test_dev.md`, one block per pair with the original, both versions with the deleted words struck through, the check result, and a line `DECISION: accept | fix | reject` and `NOTE:` for him to fill. Plus `pairs_approved.csv` template (`pair_id, decision, note`).

F2. Near-miss approval page for the 80 remaining values: `docs/plan_v3/approvals/near_miss_80.md`. Per problem: the problem, the right answer, the proposed wrong answer, how it was derived, and `DECISION:`. Flag BM0241 (no value) and apply the standing decision BM0066 = 163.

F3. Sheets. Read `ARAZ_sheets.md`, rubric v2.2 and `make_sheets.py`. Fix the document where it disagrees with the script (flags, the private seed, the leak check, the counts: 40 shared and 10 calibration). Make sure the document says exactly where the 760-reply pool file is and how Araz fetches it from his own account, and that the file is readable from there (place a copy in `$S/inbox/araz/` without opening it). Do not build sheets. Araz holds the seed.

F2b. `acl/v2/items/apply_approvals.py --near-miss <approval page>` and `--pairs <pairs_approved.csv>`: reads the filled `DECISION:` lines, updates `rx_values.csv` or the pairs file, flips the matching entries in `eval_set_v3.json` and `dev_set_v3.json` from `pending` to `ready`, and prints counts and the new sha256. It changes nothing else in those files. Unit test on a three-item example.

F4. Figure scripts in `acl/v2/figs/` for F1, F2, F3, F4 and F6 of shared plan section 11. Each reads `summary__*.json` files (and state arrays for F4), and writes PNG and PDF. Run each on mock summaries with a large MOCK watermark across the plot. Follow the layout in the shared plan: plain job names, the reference arm's row first, a two-colour scale with a neutral middle and the same colour meaning better in every column.

F5. Draft `docs/plan_v3/prereg_v2_amendment3.md` from shared plan section 10. Unsigned, with a signature line and a line for the commit hash.

F6. Copy the eight plan files into `docs/plan_v3/`.

F7. Label-day checklist `docs/plan_v3/LABEL_DAY.md`: the timetable from the WP1 files on one page.

---

## 6. Cleanup (sub-agent A, tasks A1 to A4)

Safety for every delete: build the list first, check every path starts with `$S/` (or is inside the repository for the repository pass), never follow symlinks, never pass an empty variable to `rm`.

A1. Inventory. `du` every folder under `$S` to depth 4, and list every tracked repository file over 1 MB. Write `$S/cleanup/manifest_before.tsv`: `path, bytes, mtime, class, action, reason`. Classify everything before deleting anything.

A2. Classes.

KEEP (never touch):
- `$S/private/`, `$S/ledgers/`, `$S/inbox/`, the signed predictions file and its amendments.
- Items, splits, near-miss values, approved pairs.
- Raw reply `.jsonl` of every run named in `WHAT_WE_RAN.md`, in the rev 1 to rev 5 reports, or in the milestone report.
- The 760-reply pool. The 1,160 pilot replies.
- E3 to E9 result files. The pilot withhold vector. The layer-16 pilot states.
- The folder of any job that is running or queued. The steering pilot is running.
- `milestone/` as submitted, including `milestone/archive/run_512/replies_512.jsonl`. Also `acl/gen/replies_llama_batch1_s11.jsonl`. The rubric examples cite both.

DELETE now (regenerable or duplicate). First write `manifest_deleted.tsv` with path, bytes, mtime and the script that produced it:
- Hidden-state arrays (`.npy`, `.npz`, `.pt`) from batches 1 to 4. Pilot states at layers nobody uses. These are the large files.
- Patching caches, per-token activation dumps.
- Model weight copies outside the course cache and outside `$S/v3/models/`.
- Pip, conda, Hugging Face and wandb caches. `__pycache__`, `.ipynb_checkpoints`, core dumps, editor swap files.
- Outputs of failed or cancelled jobs that hold no complete reply.
- Mock-judge dry-run outputs.
- Byte-identical duplicates (same sha256): keep the copy in the more canonical folder.
- Git worktrees whose branch is merged into `main`.

ARCHIVE (one `tar.zst` per group into `$S/archive/`, list the archive to verify it, then remove the originals):
- Replies from retired conditions (K minus, Kw, P2, PA).
- Old figures and report build folders.
- Slurm logs: those of jobs named in `WHAT_WE_RAN.md` are kept, compressed. The rest are deleted.

ASK (list in `STATUS_v3.md` with size and a one-line description. Leave in place):
- Anything over 1 GB that fits no class.
- Anything written by Abdel or Araz.

A3. Repository, on branch `cleanup/2026-11-30` cut from `main` after A5. Open a pull request. Do not merge it: Sahil reads it first.
- Remove from the tree: `docs/workorders/v2/`, the plan v2 text, one-off batch 1 to 4 scripts that nothing under `acl/v2/` imports (confirm with grep before each removal), and generated outputs committed by mistake (except the two reply files in KEEP).
- `.gitignore`: add states, adapters, model folders, `$S`-style output folders, sheets, keys. Keep `acl/v2/train/data/` and `acl/v2/results/replies/` tracked.
- `README.md`, one page: what the project asks, the folder layout of section 4, set-up in four lines, how to run and score one arm, where the plan lives.
- Remote branches: delete those fully merged into `main`. List the others with their last commit date.
- If any key-like string appears anywhere, stop and report. Do not try to fix history.

A4. Report: bytes on scratch before and after, bytes deleted and archived per class, files removed from the repository, the ASK list.

## 7. Priority if the queue is slow

1. B1 to B6, C1 to C5, D1 to D5 (the path to tomorrow's launches).
2. A1 to A6, F1 to F3 (tomorrow's human work).
3. B7, D6, D7, E1 to E5.
4. D8 run-cards (must exist by 08:00 even if everything after them is late).
5. F4 to F7, B8.

Scratch cleanup starts at once because it needs no GPU.

## 8. End of window: direction check

Write `$S/STATUS_v3.md`, 80 lines at most.

| Gate | Pass means |
| --- | --- |
| G1 scorer | `auto_fields` tests pass. Accuracy per field on the rubric examples reported. On dev pilot replies every field takes at least two values (pooled over instructions) |
| G2 data | Each turn type has at least 150 targets in `sft_A`. `dpo_A` has at least 500 pairs |
| G3 trainers | All six smoke runs finish. Memory fits the GPU. Projected full run at most 6 GPU-hours (12 for RL) |
| G4 learning | The one-epoch SFT adapter lowers leak on held-out train prompts (difference only) |
| G5 prior work | TutorRL and its base load and give a sensible tutor reply |
| G6 steering | Pilot finished, sealed summary written, the harness reproduces a steered reply, train-set vectors saved |
| G7 cleanup | Bytes freed, pull request numbers, ASK list |
| G8 hand-off | `main` has the v3 code. A fresh clone passes tests. Run-cards exist. Inbox created |

Then:
- The feasibility table: method, peak memory, seconds per step, projected GPU-hours for L and for A.
- What is running overnight and when it should finish.
- What is blocked, and on whom.
- The first three things Sahil must do tomorrow: sign amendment 3, approve the 80 near-miss values, label his 40.
- The commands Abdel and Araz run first tomorrow (set-up, the inbox `touch` test with the full inbox path written out, their first run-card).
- Anything in the work plans that the built code does not match. The plans were written before the code. If an interface had to differ, say exactly where, so the plan can be corrected before 08:00.
