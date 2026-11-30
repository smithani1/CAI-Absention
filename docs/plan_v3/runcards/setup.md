# Setup for all five run-cards (once per person)

Sahil's scratch folder and environment cannot be read by other accounts (mode 700), so each person sets up their own. Sahil keeps his own (`source ~/scratch/acl_env.sh && model_env`) and skips to step 4.

1. Code: `git clone --single-branch --branch main git@github.com:smithani1/CAI-Absention.git ~/scratch/tutor && cd ~/scratch/tutor`. Submit jobs from the repository root with no uncommitted change under `acl/v2`.
2. Environment, once per account (about 8 GB in scratch, under 1 MB at home, up to 20 minutes, no GPU, needs internet):
   ```
   bash acl/v2/env/setup_env.sh
   ```
   It makes `~/scratch/conda/envs/tutor` from `acl/v2/env/requirements_v3.txt` and the folders `$ACL_S/v3/{data,runs,replies,scores}`, `$ACL_S/ledgers` (with the header of `runs_v3.csv`) and `$ACL_S/private`. Stopped half-way: run it again. Then in every new shell, from any folder:
   ```
   source acl/v2/env/activate.sh
   ```
   This sets `$ACL_PY`, `$ACL_TRAIN_PY`, `$ACL_S` (also `$S`), the model cache (offline) and `ACL_ENV`, which the sbatch files read. No `~/scratch/acl_env.sh` is needed.
3. Data: in the repository, `acl/v2/train/data/` (agent D commits them with `DATA_CARD.md` and their sha256). Nothing is sent by hand. Clone with `git clone --single-branch --branch main`, update with `git pull origin main`, never `git fetch`.
4. Check: `python acl/v2/check_layout.py` prints `layout ok`; `python acl/v2/tests/test_train.py` (CPU, 2 minutes, all checks pass). All test files: `pytest acl/v2/tests -q` (long; a compute node is better).

Paths below use `$ACL_S` (default `~/scratch/Abstention`). `-p coe-gpu` and the `--exclude` line are already in the sbatch file. A job that ends with "BAD GPU on <node>" is resubmitted with that node added (`--exclude=atl1-1-03-011-28-0,<node>`; atl1-1-03-010-25-0 did this on 30 Nov).

RL uses the scorer and reward that are on main: `run.json` stores the sha256 of `auto_fields.py`, `reward.py` and `score_jobs.py`.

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
