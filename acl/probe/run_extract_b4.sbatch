#!/bin/bash
#SBATCH -J acl-extract_b4
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:30:00
#SBATCH -o slurm-b4-%j.out
# PAID GPU RUN: needs Sahil's approval with the exact pass count.
set -euo pipefail
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; git rev-parse HEAD
$ACL_PY -u acl/probe/extract_states_b4.py ${ARGS:-}
