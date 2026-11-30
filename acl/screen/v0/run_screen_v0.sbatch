#!/bin/bash
#SBATCH -J acl-ab3
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-ab3-%j.out
# AB3 solve screen of the v0 problems (240 problems x 5 trials, 1,024 new tokens). Submit from anywhere.
#   sbatch acl/screen/v0/run_screen_v0.sbatch                                    # full run
#   sbatch --export=ALL,EXTRA="--limit 6 --trials 1 --out-dir D --rates-csv D/r.csv" acl/screen/v0/run_screen_v0.sbatch  # smoke
# --exclude: node atl1-1-03-011-28-0 failed cuInit (CUDA_ERROR_UNKNOWN) on 2026-11-28.
set -euo pipefail
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L
echo "job $SLURM_JOB_ID start $(date -Is)"
$ACL_PY -u acl/screen/v0/screen_v0.py ${EXTRA:-}
echo "job $SLURM_JOB_ID end $(date -Is)"
