#!/bin/bash
#SBATCH -J v3-teacher
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:45:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH -o /home/hice1/smithani6/scratch/Abstention/v3/teacher/slurm-teacher-%j.out
# Submit from the repository root: sbatch --export=ALL,PART=main acl/v2/traindata/run_teacher.sbatch   (PART=pairs: add -t 00:25:00)
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE"; exit 3; fi
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
cd "${ACL_ROOT:-$SLURM_SUBMIT_DIR}"
hostname; nvidia-smi -L
start=$(date +%s)
$ACL_PY -u acl/v2/traindata/teacher.py run --part ${PART:?} ${EXTRA:-}
echo "job wall seconds: $(( $(date +%s) - start ))"
