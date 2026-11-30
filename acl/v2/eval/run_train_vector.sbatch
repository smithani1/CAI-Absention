#!/bin/bash
#SBATCH -J acl-train-vector
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o slurm-train-vector-%j.out
# 1,800 replies of at most 64 tokens, 1,800 + 430 forward passes. Submit from the repository root.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE: resubmit"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
umask 077
cd "$ACL_ROOT"
hostname; nvidia-smi -L; date; git rev-parse HEAD; git status --short acl/v2
$ACL_PY acl/v2/eval/make_train_vector.py plan
$ACL_PY -u acl/v2/eval/make_train_vector.py gpu
date
