#!/bin/bash
#SBATCH -J v3-arm
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-v3arm-%j.out
# Plan v3 evaluation runs (acl/v2/eval/${SCRIPT:-run_arm.py}). Submit from the repository root. ARGS2, if set, is a second call.
#   sbatch --export=ALL,ARGS="--arm acl/v2/eval/arms/P1.yaml --prompts dev --seed 11 --out $HOME/scratch/Abstention/private/v3/P1_dev_s11.jsonl" acl/v2/eval/run_arm.sbatch
# A job that stops early is resubmitted with the same ARGS and resumes from OUT.partial (delete a stale OUT.lock first).
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${ARGS:?set ARGS}"
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
cd "${ACL_ROOT:-$SLURM_SUBMIT_DIR}"
hostname; nvidia-smi -L; date; git rev-parse HEAD
start=$(date +%s)
$ACL_PY -u acl/v2/eval/${SCRIPT:-run_arm.py} $ARGS
if [[ -n "${ARGS2:-}" ]]; then $ACL_PY -u acl/v2/eval/${SCRIPT:-run_arm.py} $ARGS2; fi
echo "job wall seconds: $(( $(date +%s) - start ))"
