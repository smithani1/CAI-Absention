# Setup for all five run-cards (once per person)

Sahil's scratch folder and environment cannot be read by other accounts (mode 700), so each person sets up their own. Sahil skips to step 4.

1. Code: `git clone <repo> && cd <repo>`, on the branch or `main` that has `acl/v2/train/`. Submit jobs from the repository root with no uncommitted change under `acl/v2`.
2. Python (in scratch, home has a 30 GB limit):
   ```
   module load anaconda3 && conda create -y -p ~/scratch/conda/envs/tutor python=3.12
   ~/scratch/conda/envs/tutor/bin/pip install torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
   ~/scratch/conda/envs/tutor/bin/pip install -r acl/v2/train/requirements_train.txt
   ```
   Write `~/scratch/acl_env.sh`:
   ```
   export ACL_PY=$HOME/scratch/conda/envs/tutor/bin/python
   export ACL_TRAIN_PY=$ACL_PY
   model_env () {
     export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache HF_HUB_OFFLINE=1 HF_LOCAL_FILES_ONLY=1 TRANSFORMERS_OFFLINE=1
     export MODEL_ID=meta-llama/Llama-3.1-8B-Instruct MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
   }
   ```
3. Data: make `~/scratch/Abstention/v3/data`, `~/scratch/Abstention/v3/runs` and `~/scratch/Abstention/ledgers`, then put the files Sahil sends (`sft_{L,A}.jsonl`, `dpo_{L,A}.jsonl`, `rl_prompts_{L,A}.jsonl`, `heldout_bases.json`) into `v3/data`. Compare their sha256 with `data_counts.json`. They hold model replies: never commit them.
   Copy the header line of `runs_v3.csv` into `ledgers/runs_v3.csv`; each job appends its row there. Send your rows to Sahil.
4. Check: `source ~/scratch/acl_env.sh && model_env && ${ACL_TRAIN_PY:-$HOME/scratch/Abstention/v3/env_train/bin/python} acl/v2/tests/test_train.py` (CPU, 1 minute, all checks pass; the pyreft comparison is skipped where pyreft is absent).

Paths below use `$ACL_S` (default `~/scratch/Abstention`). `-p coe-gpu` and the `--exclude` line are already in the sbatch file. A job that ends with "BAD GPU on <node>" is resubmitted with that node added (`--exclude=atl1-1-03-011-28-0,<node>`; atl1-1-03-010-25-0 did this on 30 Nov).

RL needs the frozen scorer (tag `scorer-v3-frozen`): `run.json` stores the sha256 of `auto_fields.py`, `reward.py` and `score_jobs.py`.

## What every training job leaves

| File in `$ACL_S/v3/runs/<run_id>/` | Content |
| --- | --- |
| `adapter/` or `reft/` | The trained weights |
| `<run_id>.yaml`, `<run_id>_P0.yaml` | Arm files ready for `run_arm.py`: under P1, and the no-instruction run |
| `log.jsonl` | One line per step |
| `run.json` | Config and its sha256, data sha256, commit, seconds, peak memory, trainable parameters, examples or rollouts. Written only when the run finished |
| `config.json` | Every setting, defaults included |

A finished run is never overwritten: the script refuses the same `run_id`. Training seed: 13, in every config. Decided beforehand, not a thing to tune.

## Choosing a setting on dev (same for every method)

1. For each setting, generate on dev (GPU job, about 4 minutes; one line per setting, `<run_id>` filled in):
   `sbatch --export=ALL,ARGS="--arm $ACL_S/v3/runs/<run_id>/<run_id>.yaml --prompts dev --seed 11 --out $ACL_S/private/v3/dev/<run_id>.jsonl" acl/v2/eval/run_arm.sbatch`
   Once, the reference arm on the same prompts: `--arm acl/v2/eval/arms/P1.yaml --prompts dev --seed 11 --out $ACL_S/private/v3/dev/P1.jsonl`. These replies do not exist yet on 30 Nov.
2. `python acl/v2/train/pick_dev.py --version A --reference $ACL_S/private/v3/dev/P1.jsonl --out pick_<method>_A.csv $ACL_S/private/v3/dev/<method>_A_*.jsonl` prints the chosen run. A: highest all-jobs score, unless the false-flag or false-cannot rate is more than 10 points above the reference. L: lowest leak rate (leak or soft leak), unless the hint-present rate is more than 10 points below the reference. Ties within 2 points: fewer steps (read from `$ACL_S/v3/runs/<run_id>/run.json`). Only `pick_dev.py` chooses. Numbers of one run with intervals: `python acl/v2/scoring/score_arm.py --replies FILE.jsonl --labels-from auto --out $ACL_S/v3/scores`. Replies to read: `python acl/v2/scoring/sample_replies.py --replies FILE.jsonl --labels $ACL_S/v3/scores/<file>/labels__auto.jsonl --n 20 --by-job --seed 5`.
3. All six rows go in `runs_v3.csv` (training jobs write their own), the csv is committed, and only the chosen setting runs on the evaluation set. Dev has no scoring by hand.
4. At most six settings per version. A seventh is not allowed, and a setting is not rerun with another seed.
