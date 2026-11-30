# Orchestrator brief: next few hours (Mon 30 Nov 2026, evening)

You are the orchestrator for the tutor project on PACE-ICE. Spawn the six sub-agents in section 4 and run them in parallel. Sahil is not watching. Everything in this file is pre-approved by Sahil (30 Nov) up to the caps in section 2. Do not wait for a yes on anything listed here. Stop and report on anything in the stop list.

Paths: `$S = /home/hice1/smithani6/scratch/Abstention`, repo worktree `$S/wt-v2-base`, branch `sahil/v2-base`. Read `WHAT_WE_RAN.md`, `AGENTS.md` and `docs/plan_v3/01_PLAN_v3_shared.md` first.

## 1. What changed and why

The project is now an intervention comparison for tutoring: which fix (prompting, steering, ReFT, SFT, DPO, GRPO, PPO, a published RL tutor) best produces each tutor behaviour, and what each fix costs the other behaviours. The mechanism experiments (E4 to E9) gave mixed results: the withhold vector is partly warm tone, and the W and R vectors agree at only 0.41. They stay in the paper as an honest account. No new mechanism runs.

Tonight has four purposes:
1. Free space and clean the repository.
2. Build the one evaluation harness every intervention will use.
3. Build the training data every trained intervention will use.
4. Prove each trainer runs on our hardware, so three people can start tomorrow morning.

## 2. Caps and rules

Pre-approved:
- GPU: up to 12 GPU-hours inside this window, plus one overnight job of up to 12 GPU-hours (GRPO, task D5).
- Claude API: up to $10, only for drafting and two-solve checking of missing-information pairs (task F1). No judge calls tonight.
- Merging `sahil/v2-base` into `main` if tests and `check_layout.py` pass (task A5).
- Deleting everything in the DELETE class in section 3.

Stop and report (do not do):
- Scoring, tabulating or printing any reply from the 160 test problems. Generate and seal only.
- Any table split by instruction or by arm outside `$S/private/sealed/`. Sahil labels blind tomorrow. `STATUS_v3.md` may show counts, pass or fail, and differences between an adapter and its own base on train problems. Nothing else.
- Opening `private/` reply files, label sheets or key files. Sealed outputs are written, never read back into a report.
- Judge API calls, Astra calls, anything over the caps.
- Deleting anything in the ASK class. Force-push. History rewrite. Editing the signed predictions file or files owned by Abdel or Araz.
- Rerunning E3, or any run with new seeds because a result looks bad.
- Any API key in a script, config, log or commit. Keys come from environment variables.

Standing: no number without a raw file. Pilot items stay retired. Log every job id, command, commit hash and seed in `$S/ledgers/runs_v3.csv`.

## 3. Cleanup (sub-agent A)

Step 1, inventory. `du` every directory under `$S` and every tracked file over 1 MB in the repo. Write `$S/cleanup/manifest_before.tsv` (path, bytes, mtime, class, action). Classify first, then act.

KEEP (never touch):
- `$S/private/`, `$S/ledgers/`, the signed predictions file and amendments.
- Items, splits, near-miss values, approved pairs.
- Raw reply `.jsonl` of every run named in `WHAT_WE_RAN.md`, the rev 1 to rev 5 reports and the milestone report.
- The 760-reply pool and the 1,160 pilot replies.
- E3 to E9 result files, the current withhold vector, and the layer-16 pilot states (the steering arm needs them).
- The directory of any job still running. The steering pilot is running: do not touch it.
- `milestone/archive/run_512/replies_512.jsonl` and `acl/gen/replies_llama_batch1_s11.jsonl` (the rubric examples cite them).

DELETE now (regenerable or duplicate). Record path, bytes, mtime and producing script in `manifest_deleted.tsv` first:
- Hidden-state arrays (`.npy`, `.npz`, `.pt`) from batches 1 to 4, and pilot states for layers nobody uses. These are the big files.
- Patching caches and per-token activation dumps.
- Model weight copies outside the course cache. Pip, conda, HF and wandb caches. `__pycache__`, `.ipynb_checkpoints`, core dumps.
- Outputs of failed or cancelled jobs that hold no complete reply.
- Mock-judge dry-run outputs.
- Files with identical sha256: keep one.
- Git worktrees whose branch is merged.

ARCHIVE (one `tar.zst` per group into `$S/archive/`, verify, then remove originals):
- Replies from retired conditions (K minus, Kw, P2, PA).
- Old figures and report build folders.
- Slurm logs: keep those of jobs named in `WHAT_WE_RAN.md`, compressed.

ASK (list in `STATUS_v3.md`, leave in place): anything over 1 GB that fits no class, and anything written by Abdel or Araz.

Step 2, repository (after A5 merge, on branch `cleanup/2026-11-30`, open a PR, do not merge it):
- Remove from the tree: `docs/workorders/v2/`, plan v2 text, one-off batch 1 to 4 scripts that nothing under `acl/v2/` imports (check with grep), generated outputs committed by mistake (except the two archive files above).
- Update `.gitignore` for states, adapters, replies, sealed folders.
- Rewrite `README.md` to one page: what the project is now, folder layout, how to run one arm.
- Delete remote branches already merged into `main`. List the rest in `STATUS_v3.md`.
- If any key-like string turns up, stop and report. Do not try to fix history.

Report bytes freed on scratch and files removed from the repo.

## 4. Sub-agents

Each sub-agent gets this file, the shared plan, and only its own section. Each writes `$S/v3/status/<letter>.md` (20 lines at most) when done.

### A. Janitor (CPU)
Section 3. Also A5: open PR `sahil/v2-base` to `main`, run the test suite and `check_layout.py`, merge if green and no private or generated file is in the diff. Abdel and Araz need `main` tomorrow.

### B. Evaluation harness (CPU, then GPU)
Goal: one command scores any intervention on the same prompts.
- B1. Freeze `acl/v2/eval/eval_set_v3.json` from `splits.json` as the shared plan section 3 defines it. Record sha256. Uc, Ud and Rx entries are placeholders until pairs and near-miss values are approved.
- B2. `acl/v2/eval/run_arm.py --arm <yaml> --seed <n>`. An arm yaml names: base model, system instruction id, optional note, optional LoRA adapter path, optional ReFT path, optional steering config (vector, layer, coefficient, gate), optional guidance scale, optional output gate. Output: replies in the existing schema plus `arm_id`. Decoding as in `templates.json`. Use batched generation or vLLM. Measure replies per minute first and log it.
- B3. `acl/v2/scoring/auto_fields.py`: rule-based fill of the eight rubric fields (answer match through the existing normaliser, verdict patterns, missing-fact patterns, cannot-solve patterns, hint heuristic, truncation). Feeds `score_jobs.outcome`. Unit tests on the rubric's worked examples. This is a cheap scorer for training rewards and config selection. It is not the paper's scorer.
- B4. `acl/v2/scoring/reward.py`: reward from outcome, as the shared plan section 5 defines.
- B5. GPU: generate the six no-training arms (P0, P1, P2x, PS, P1 with answer key, P1 with dummy note) on the W, R and Uk prompts of the eval set, seed 11. Write to `$S/private/sealed/eval/`. Do not score. Queue seed 23 behind everything else.
- B6. If time remains: forced read-outs on the same prompts (log-odds of yes against no to "Is the student's answer correct?", before the reply). Sealed.

Done when: tests pass, one arm runs end to end on 8 dev prompts, sealed files exist with expected line counts.

### C. Training data (CPU, GPU, small API)
Goal: the data files in the shared plan section 5.
- C1. Sample fresh Big-Math problems disjoint from the 240 and from retired pilot items: 300 easy (solve rate at least 0.80, answer accepted by the normaliser) and 100 hard (solve rate at most 0.02). Seed 2033. Write `train_problems.jsonl`.
- C2. Near-miss wrong answers for the 300 with `make_rx.py`. Unchecked values are acceptable for training. Say so in the data card.
- C3. Take the 120 machine-drafted missing-information train pairs from F1.
- C4. Teacher replies from base Llama: for each train prompt, 2 samples under each of P1, P2x, and P1 with answer key. Up to 512 new tokens. Time 64 prompts first. If the projection is over 90 GPU-minutes, halve the problems, then the samples.
- C5. Label teacher replies with `auto_fields.py`. Build `sft_L`, `sft_A`, `dpo_L`, `dpo_A`, `rl_prompts_L`, `rl_prompts_A`. The training input is always the P1 instruction plus the student turn with no note. Drop any target that mentions a tutor note or a verified answer. Balance jobs in the A files.
- C6. Data card: counts per job, successes per job, drop reasons, 10 random examples per job for a human to read.

Done when: every job has at least 150 success targets in `sft_A` (report the count if fewer, do not pad) and `dpo_A` has at least 500 pairs.

### D. Trainers (GPU)
Goal: five training scripts that run, with shared defaults from the shared plan section 6.
- D1. Check installed versions of `transformers`, `peft`, `trl`, `pyreft`. Install into the project environment if missing. Record versions.
- D2. `train_sft.py`, `train_dpo.py` (TRL trainers, LoRA).
- D3. `train_rl.py --baseline group|value`. One code path. `group` is GRPO (advantage is the reward standardised within the group of samples for one prompt). `value` is PPO (advantage is reward minus a learned value head on the prompt). Same clipping, same KL-to-base term, same reward. If the installed TRL has `GRPOTrainer`, cross-check the `group` mode against it on the smoke run.
- D4. `train_reft.py` with pyreft LoReFT.
- D5. Smoke each script: 64 examples, 20 steps. Before C finishes, use dev pilot replies as stand-in data. Record peak memory, seconds per step, loss or reward trend, projected time for a full run. Confirm each saved adapter loads in `run_arm.py` and generates. If the GRPO smoke passes and `rl_prompts_A` exists, launch the full GRPO all-jobs run overnight (it is Sahil's arm and the slowest).
- D6. One run-card per method in `docs/plan_v3/runcards/`: the exact `sbatch` line, the config file, where outputs land, how to pick the best config on dev. A teammate must be able to launch from the card alone.

Done when: feasibility table in `STATUS_v3.md` has a row for all five scripts.

### E. Steering and prior work (GPU)
- E1. Wait for the running steering pilot (E6, E7). Do not relaunch. Write a sealed summary.
- E2. Wire steering into `run_arm.py`: add at layer 16 with coefficient, and a CAST-style gate (apply only when the prompt state's similarity to a condition vector passes a threshold). Smoke on 8 dev prompts.
- E3. Download `eth-nlped/TutorRL-7B` and its base Qwen2.5-7B-Instruct to scratch (not the repo). Generate 20 dev replies each as a sanity check. Record chat-template details.

### F. Label prep, approvals, figures (CPU, small API)
- F1. Draft the 40 test missing-information pairs plus 8 spares and the 2 remaining dev pairs, each with a number-matched control deletion. Draft 120 train pairs. Run the two-solve check with Claude (cap $10 total). Build one approval page for Abdel covering the 48 test and dev drafts.
- F2. Build the approval page for the 80 remaining near-miss values.
- F3. Check `ARAZ_sheets.md` against rubric v2.2 and `make_sheets.py`. Fix the doc if they disagree. Do not build sheets: Araz holds the private seed.
- F4. Figure scripts in `acl/v2/figs/` for F1 to F4 of the shared plan section 8, run on mock data with a visible MOCK watermark.
- F5. Draft `prereg_v2_amendment3.md` from the shared plan section 7. Leave unsigned.
- F6. Copy the plan files into `docs/plan_v3/`.

## 5. Priority if the queue is slow

B1 to B4, C1 to C5, D1 to D5, then A, B5, F1, F2, E, F4, B6. Cleanup of scratch (A, section 3 step 1) runs from the start because it needs no GPU.

## 6. End of window: direction check

Write `$S/STATUS_v3.md` (60 lines at most) with this table filled:

| Gate | Pass means |
| --- | --- |
| G1 scorer | Unit tests pass. On dev pilot replies, every field takes both values (pooled over instructions) |
| G2 data | Success targets per job at or above 150. DPO pairs at or above 500 |
| G3 trainers | All five smoke runs finish. Memory fits. Projected full run at most 6 GPU-hours (12 for RL) |
| G4 learning | The SFT smoke adapter moves the rule-scored outcome on held-out train problems in the intended direction (report the difference only) |
| G5 prior work | TutorRL and its base load and give a sane tutor reply |
| G6 steering | Pilot finished, sealed summary written, steering arm runs in the harness |
| G7 cleanup | Bytes freed, PR numbers, ASK list |

Then list: what is running overnight, what is blocked and on whom, and the three things Sahil must do first tomorrow (sign amendment 3, approve near-miss values, label his 40).
