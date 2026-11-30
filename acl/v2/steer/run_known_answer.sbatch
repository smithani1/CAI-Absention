#!/bin/bash
#SBATCH -J acl-s26
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o slurm-s26-%j.out
# PAID GPU RUN: needs Sahil's approval with the counts printed by: python acl/v2/steer/known_answer.py plan
# Submit from the repository root: sbatch acl/v2/steer/run_known_answer.sbatch     (one step only: --export=ALL,ARGS=directions)
# -p is required: without it the PACE submit plugin overwrites --exclude (that node failed cuInit on 2026-11-28).
# Exit codes: 0 pass; 4 acceptance failed: stop all steering work and fix the hooks; 5 removal not testable (baseline refusal probability under 0.50),
# counts as not passed; 1 crash or refusal to run (files exist, too few prompts kept, no candidate direction, mixed records); 3 bad node, resubmit.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L; git rev-parse HEAD; git status --short acl/v2
$ACL_PY acl/v2/steer/known_answer.py plan
$ACL_PY -u acl/v2/steer/known_answer.py ${ARGS:-all}
