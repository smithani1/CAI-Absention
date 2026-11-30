#!/bin/bash
#SBATCH -J acl-s7
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-s7-%j.out
# S7 fallback reply generation (300 replies). Submit from the repo root.
#   sbatch acl/probe/run_extract.sbatch                       # full run on acl/items/items_v0.jsonl
#   sbatch --export=ALL,EXTRA="--items X --limit 6 --out Y" acl/probe/run_extract.sbatch   # smoke test
# --exclude: node atl1-1-03-011-28-0 failed cuInit (CUDA_ERROR_UNKNOWN) on 2026-11-28.
set -euo pipefail
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L
$ACL_PY -u acl/probe/generate_fallback.py ${EXTRA:-}
