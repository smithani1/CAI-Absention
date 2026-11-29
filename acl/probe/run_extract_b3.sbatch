#!/bin/bash
#SBATCH -J acl-b3
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:40:00
#SBATCH -o /home/hice1/smithani6/scratch/Abstention/states/logs/b3-%j.out
# PAID GPU RUN: needs Sahil's approval.  sbatch --export=ALL,JOB=1 acl/probe/run_extract_b3.sbatch
set -euo pipefail
source ~/scratch/acl_env.sh && model_env
cd ${REPO:-/storage/ice1/0/7/smithani6/Abstention/wt-b3}
hostname; nvidia-smi -L; git rev-parse HEAD
$ACL_PY -u acl/probe/extract_states_b3.py --job ${JOB:?set JOB=1 or 2}
