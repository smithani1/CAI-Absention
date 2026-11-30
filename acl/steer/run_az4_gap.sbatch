#!/bin/bash
#SBATCH -J acl-az4gap
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 00:30:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-az4gap-%j.out
# AZ4-fix real-model check of --alpha-units gap. NOT SUBMITTED (needs Sahil's go-ahead).
# No text is generated: fp32 teacher-forced prefill + 3 decode steps on 4 P1 prompts, d_key_high at
# layer 16, alpha 1 in gap units (and in norm units), compared with an unhooked pure recorder.
# Writes acl/steer/results/harness_gpu_gap.json. Expected: ~3 min on 1 H100 (the fp32 load is ~32 GB).
#   sbatch acl/steer/run_az4_gap.sbatch          # REPO_DIR=... to run from another checkout
set -uo pipefail
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L
$ACL_PY -u acl/steer/test_steer.py                       # CPU suite first (includes gap units)
$ACL_PY -u acl/steer/test_steer.py --gpu --tests exact_gap
