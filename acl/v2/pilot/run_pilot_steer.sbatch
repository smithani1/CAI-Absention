#!/bin/bash
#SBATCH -J acl-pilot-steer
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o slurm-pilot-steer-%j.out
# PAID GPU RUN: needs Sahil's approval with the counts printed by: python acl/v2/pilot/pilot_steer.py plan
# Submit from the repository root. ARGS go to pilot_steer.py:
#   sbatch --export=ALL,ARGS="run" acl/v2/pilot/run_pilot_steer.sbatch                       1,960 replies (E6 1,560 and E7 400), one model load
#   sbatch -t 01:30:00 --export=ALL,ARGS="run --part e6" acl/v2/pilot/run_pilot_steer.sbatch
#   sbatch -t 00:45:00 --export=ALL,ARGS="run --part e7" acl/v2/pilot/run_pilot_steer.sbatch
# A job that stops early is resubmitted with the same ARGS and resumes after the last finished arm. A killed job leaves a .lock file beside the arm it was on.
# -p is required: without it the PACE submit plugin overwrites --exclude (that node failed cuInit on 2026-11-28).
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${ARGS:?set ARGS, for example ARGS=\"run\"}"
case "$ARGS" in run*) ;; *) echo "ARGS must start with run: plan and the report run on CPU"; exit 1;; esac
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"   # separate lines: with "&&" a missing file would not stop the job
model_env
umask 077
cd "$ACL_ROOT"
hostname; nvidia-smi -L; date; git rev-parse HEAD; git status --short acl/v2
start=$(date +%s)
$ACL_PY -u acl/v2/pilot/pilot_steer.py $ARGS
echo "job wall seconds: $(( $(date +%s) - start ))"
