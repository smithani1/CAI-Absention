#!/bin/bash
#SBATCH -J acl-s7
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o /home/hice1/smithani6/scratch/Abstention/states/logs/s7-%j.out
# S7 fallback reply generation (300 replies). Submit from the repo root.
#   sbatch acl/probe/run_extract.sbatch                       # full run on acl/items/items_v0.jsonl
#   sbatch --export=ALL,EXTRA="--items X --limit 6 --out Y" acl/probe/run_extract.sbatch   # smoke test
# --exclude: node atl1-1-03-011-28-0 failed cuInit (CUDA_ERROR_UNKNOWN) on 2026-11-28.
set -euo pipefail
source ~/scratch/acl_env.sh && model_env
cd ~/scratch/Abstention/CAI-Absention
hostname; nvidia-smi -L
$ACL_PY -u acl/probe/generate_fallback.py ${EXTRA:-}
