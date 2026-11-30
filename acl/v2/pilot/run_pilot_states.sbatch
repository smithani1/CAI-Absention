#!/bin/bash
#SBATCH -J acl-pilot-states
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o slurm-pilot-states-%j.out
# GPU RUN: needs approval with the counts printed by: python acl/v2/pilot/pilot_states.py --count   (1,380 passes + 5, about 1.1 GB)
# Submit from the repository root: sbatch acl/v2/pilot/run_pilot_states.sbatch      (files elsewhere: --export=ALL,ARGS="--dev2 /path")
# Exit codes: 0 all checks pass; 4 a check failed; 1 refusal or crash; 3 bad node, resubmit.
# Resubmit unchanged to resume: finished files are checked and skipped. A killed job can leave a .lock, see its message.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; git rev-parse HEAD; git status --short acl/v2
$ACL_PY acl/v2/pilot/pilot_states.py --count
$ACL_PY -u acl/v2/pilot/pilot_states.py ${ARGS:-}
