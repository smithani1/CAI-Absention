#!/bin/bash
#SBATCH -J acl-steer-smoke
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:20:00
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE: resubmit"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
umask 077
cd "$ACL_ROOT"
D=$HOME/scratch/Abstention/private/v3/steer_smoke; A=acl/v2/eval/arms
hostname; date; git rev-parse HEAD; git status --short acl/v2
$ACL_PY -u acl/v2/eval/run_arm.py --arm $A/P1.yaml --arm $A/steer_plain.yaml --arm $A/steer_gated.yaml --arm $A/steer_random.yaml --prompts $D/prompts.jsonl --seed 11 --tier v3smoke --out-dir $D
$ACL_PY acl/v2/eval/smoke_steer.py check
date
