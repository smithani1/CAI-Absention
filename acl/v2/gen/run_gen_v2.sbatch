#!/bin/bash
#SBATCH -J acl-v2-gen
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-v2gen-%j.out
# Plan v2.1 generation (acl/v2/gen/generate.py). Submit from the repository root; ARGS go to the script.
#   sbatch --export=ALL,ARGS="smoke --out $HOME/scratch/smoke_v2.jsonl" acl/v2/gen/run_gen_v2.sbatch
#   sbatch --export=ALL,ARGS="run --what pool1 --seed 11" acl/v2/gen/run_gen_v2.sbatch
# A job that stops early is resubmitted with the same ARGS and resumes from OUT.partial. -p coe-gpu keeps --exclude (see acl/gen/run_gen.sbatch).
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${ARGS:?set ARGS, for example ARGS=\"run --what pool1 --seed 11\"}"
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"   # separate lines: with "&&" a missing file would not stop the job
model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; date
start=$(date +%s)
$ACL_PY -u acl/v2/gen/generate.py $ARGS
echo "job wall seconds: $(( $(date +%s) - start ))"
