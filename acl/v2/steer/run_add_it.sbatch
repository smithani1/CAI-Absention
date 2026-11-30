#!/bin/bash
#SBATCH -J acl-s29
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o slurm-s29-%j.out
# PAID GPU RUN: needs Sahil's approval with the counts printed by: python acl/v2/steer/add_it.py plan
# Submit from the repository root. ARGS go to add_it.py:
#   sbatch --export=ALL,ARGS="dev" acl/v2/steer/run_add_it.sbatch                                   5,760 replies, 144 batches
#   sbatch -t 01:00:00 --export=ALL,ARGS="dev --layers 8" acl/v2/steer/run_add_it.sbatch              640 replies (layers can run as separate jobs)
#   sbatch --export=ALL,ARGS="test" acl/v2/steer/run_add_it.sbatch                                  7,840 replies, 196 batches
#   sbatch -t 02:30:00 --export=ALL,ARGS="test --seed 11" acl/v2/steer/run_add_it.sbatch            3,920 replies (seeds can run as separate jobs)
# A job that stops early is resubmitted with the same ARGS and resumes after the last finished batch. A killed job leaves a .lock file: see ADD_IT.md.
# -p is required: without it the PACE submit plugin overwrites --exclude (that node failed cuInit on 2026-11-28).
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${ARGS:?set ARGS, for example ARGS=\"dev\"}"
case "$ARGS" in dev*|test*) ;; *) echo "ARGS must start with dev or test: the other steps run on CPU"; exit 1;; esac
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"   # separate lines: with "&&" a missing file would not stop the job
model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; date; git rev-parse HEAD; git status --short acl/v2
start=$(date +%s)
$ACL_PY -u acl/v2/steer/add_it.py $ARGS
echo "job wall seconds: $(( $(date +%s) - start ))"
