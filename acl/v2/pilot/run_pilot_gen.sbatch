#!/bin/bash
#SBATCH -J acl-pilot-gen
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:30:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o slurm-pilotgen-%j.out
# Submit from the repository root: sbatch --export=ALL,WHATS="2dev kndev" acl/v2/pilot/run_pilot_gen.sbatch
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
cd "$ACL_ROOT"
hostname; nvidia-smi -L
for w in ${WHATS:?}; do $ACL_PY -u acl/v2/pilot/pilot_gen.py run $w; done
