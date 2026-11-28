#!/bin/bash
#SBATCH -J acl-az4
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH -t 01:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o /home/hice1/smithani6/scratch/Abstention/states/logs/az4-%j.out
# AZ4 harness tests on Llama-3.1-8B-Instruct. Submit from anywhere:
#   sbatch acl/steer/run_az4.sbatch                                              # CPU tests + mapping alpha0 random large exact
#   sbatch --export=ALL,EXTRA="--tests reverse --alpha-rev 1" acl/steer/run_az4.sbatch
# --exclude: node atl1-1-03-011-28-0 failed cuInit (CUDA_ERROR_UNKNOWN) on 2026-11-28.
set -uo pipefail
source ~/scratch/acl_env.sh && model_env
cd /storage/ice1/0/7/smithani6/Abstention/wt-AZ4-steer
hostname; nvidia-smi -L
if [ -z "${EXTRA:-}" ]; then $ACL_PY -u acl/steer/test_steer.py; fi
$ACL_PY -u acl/steer/test_steer.py --gpu ${EXTRA:-}
