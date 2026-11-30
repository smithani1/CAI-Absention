#!/bin/bash
#SBATCH -J v3-train
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o slurm-v3train-%j.out
# One trainer. Submit from the repository root of a committed tree:
#   sbatch -t 02:00:00 --export=ALL,AGENT=Abdel,ARGS="train_sft.py --config acl/v2/train/configs/sft_A_lr1e-4_ep2.yaml" acl/v2/train/run_train.sbatch
# ACL_S (scratch folder with v3/, private/, ledgers/) and ACL_ENV (acl_env.sh) default to Sahil's. ACL_TRAIN_PY is the python of v3/env_train.
set -euo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE $(hostname -s): resubmit"; exit 3; fi
: "${ARGS:?set ARGS, for example ARGS=\"train_sft.py --config acl/v2/train/configs/sft_A_lr1e-4_ep2.yaml\"}"
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}; cd "$ACL_ROOT"
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"
model_env
export ACL_S=${ACL_S:-$HOME/scratch/Abstention} PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_DATASETS_CACHE=${TMPDIR:-/tmp}/hf_ds_$SLURM_JOB_ID
PY=${ACL_TRAIN_PY:-$ACL_S/v3/env_train/bin/python}
umask 027
$PY -c "import torch; torch.zeros(1).cuda()" || { echo "BAD GPU on $(hostname -s): resubmit with that node added to --exclude"; exit 3; }
hostname; nvidia-smi -L; date; git rev-parse HEAD; git status --short -uno acl/v2
start=$(date +%s)
finish () {
  code=$?; el=$(( $(date +%s) - start )); st=$([[ $code == 0 ]] && echo done || echo "exit $code")
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
  printf '%s,%s,"%s","%s",%s,13,%s,%d:%02d:%02d,%s\n' "$SLURM_JOB_ID" "${AGENT:-D}" "${PURPOSE:-train}" "$ARGS" "$(git rev-parse --short HEAD)" "$gpu" $((el/3600)) $((el%3600/60)) $((el%60)) "$st" >> "$ACL_S/ledgers/runs_v3.csv"
  echo "job wall seconds: $el exit $code"
}
trap finish EXIT
cd "$ACL_ROOT"; $PY -u acl/v2/train/$ARGS
