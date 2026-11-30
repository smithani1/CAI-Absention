#!/bin/bash
#SBATCH -J acl-s27
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o slurm-s27-%j.out
# PAID GPU RUN: needs Sahil's approval with the counts printed by: python acl/v2/states_code/extract_states_v2.py --count
# Submit from the repository root, with the free scratch quota in GB (limit minus usage in pace-quota; 8 or more):
#   sbatch --export=ALL,FREE_GB=<free GB> acl/v2/states_code/run_states.sbatch          (one tier: add ARGS="--tiers 1c")
# Reply files elsewhere: ARGS="--gen-dir /path". The old state files were made on an H100; another GPU can break the join.
# Exit codes: 0 all checks pass; 4 a check failed (if the preflight failed, nothing was extracted); 1 refusal or crash; 3 bad node, resubmit.
# A job that stops early is resubmitted unchanged: finished files are checked and skipped. A killed job leaves a .lock, see its message.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${FREE_GB:?set FREE_GB to the free scratch quota in GB}"
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; git rev-parse HEAD; git status --short acl/v2
$ACL_PY acl/v2/states_code/extract_states_v2.py --count
$ACL_PY -u acl/v2/states_code/extract_states_v2.py --mode "${MODE:-split}" --free-gb "$FREE_GB" ${ARGS:-}
$ACL_PY acl/v2/states_code/check_states.py ${ARGS:-}
