#!/bin/bash
#SBATCH -J acl-az2
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-az2-%j.out
# AZ2 reply generation (acl/gen/generate_batch.py). Submit from anywhere; ARGS go to the script.
#   sbatch --export=ALL,ARGS="--seed 11" acl/gen/run_gen.sbatch                       # full seed-11 run
#   sbatch --export=ALL,ARGS="--check" acl/gen/run_gen.sbatch                         # batched-vs-unbatched check
#   sbatch --export=ALL,ARGS="--seed 11 --prompts P0 --limit 12 --out X" acl/gen/run_gen.sbatch   # smoke test
# --exclude: node atl1-1-03-011-28-0 failed cuInit (CUDA_ERROR_UNKNOWN) on 2026-11-28.
# Without an explicit -p the PACE submit plugin overwrites --exclude (ExcNodeList=atl1-2-03-021-36-0);
# with -p coe-gpu it is kept. The guard below is a second line of defence:
# it exits at once on the broken node; resubmit if that happens.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; date
start=$(date +%s)
$ACL_PY -u acl/gen/generate_batch.py ${ARGS:-}
echo "job wall seconds: $(( $(date +%s) - start ))"
