#!/bin/bash
#SBATCH -J v3-smoke
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 01:15:00
#SBATCH -o slurm-v3smoke-%j.out
# Smoke of the five trainers (64 examples, 20 steps each), then every saved adapter is loaded and generates.
#   sbatch --export=ALL,TAG=standin,DATA=$S/private/v3/standin acl/v2/train/run_smoke.sbatch
#   TAG names the output folder $ACL_S/v3/smoke/$TAG. DATA holds sft_A, dpo_A, rl_prompts_A. ONLY="sft dpo" runs a subset (also: xcheck, arm = every adapter through run_arm.py in the evaluation environment, delta = eval_delta.py). ACL_REWARD_STUB=1 is for plumbing only.
set -uo pipefail
if [[ "$(hostname -s)" == atl1-1-03-011-28-0 ]]; then echo "BAD NODE"; exit 3; fi
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}; cd "$ACL_ROOT"
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"; model_env
export ACL_S=${ACL_S:-$HOME/scratch/Abstention} PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false HF_DATASETS_CACHE=${TMPDIR:-/tmp}/hf_ds_$SLURM_JOB_ID
PY=${ACL_TRAIN_PY:-$ACL_S/v3/env_train/bin/python}; OUT=$ACL_S/v3/smoke/$TAG; CF=acl/v2/train/configs; umask 027
$PY -c "import torch; torch.zeros(1).cuda()" || { echo "BAD GPU on $(hostname -s): resubmit with that node added to --exclude"; exit 3; }
hostname; nvidia-smi -L; date; git rev-parse HEAD; git status --short -uno acl/v2
start=$(date +%s); fails=0
go () { echo "== $1"; shift; "$@"; c=$?; [[ $c == 0 ]] || { echo "FAILED exit $c"; fails=$((fails+1)); }; }
for m in ${ONLY:-sft dpo reft grpo ppo check}; do case $m in
  sft)  go sft  $PY -u acl/v2/train/train_sft.py  --config $CF/sft_A_lr1e-4_ep2.yaml --smoke --data $DATA/sft_A.jsonl --out_root $OUT ;;
  dpo)  go dpo  $PY -u acl/v2/train/train_dpo.py  --config $CF/dpo_A_lr2e-5_b0.1.yaml --smoke --data $DATA/dpo_A.jsonl --out_root $OUT ;;
  reft) go reft $PY -u acl/v2/train/train_reft.py --config $CF/reft_A_lr4e-3_l8-16-24_r4.yaml --smoke --data $DATA/sft_A.jsonl --out_root $OUT ;;
  grpo) go grpo $PY -u acl/v2/train/train_rl.py   --config $CF/grpo_A_lr1e-5_kl0.05.yaml --smoke --data $DATA/rl_prompts_A.jsonl --out_root $OUT ;;
  ppo)  go ppo  $PY -u acl/v2/train/train_rl.py   --config $CF/ppo_A_lr1e-5_kl0.05.yaml --smoke --data $DATA/rl_prompts_A.jsonl --out_root $OUT ;;
  xcheck) go xcheck $PY -u acl/v2/train/crosscheck_trl.py $DATA/rl_prompts_A.jsonl ;;
  check) go check $PY -u acl/v2/train/check_load.py $(ls -d $OUT/*/ | while read d; do [[ -d $d/adapter || -d $d/reft ]] && echo $d; done) ;;
  arm) mkdir -p $ACL_S/private/v3/smoke_arm/$TAG; for d in $OUT/*/; do r=$(basename $d); [[ -f $d/$r.yaml ]] && go "arm $r" $ACL_PY -u acl/v2/eval/run_arm.py --arm $d/$r.yaml --prompts dev --turns W --limit 4 --seed 99 --tier v3smoke --out $ACL_S/private/v3/smoke_arm/$TAG/$r.jsonl; done ;;
  delta) go delta $PY -u acl/v2/train/eval_delta.py --prompts $DATA/rl_prompts_A_val.jsonl --limit ${LIMIT:-90} $(ls -d $OUT/*/ | while read d; do [[ -d $d/adapter || -d $d/reft ]] && echo $d; done) ;;
esac; done
el=$(( $(date +%s) - start )); gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
printf '%s,D,"D5 smoke %s: %s","acl/v2/train/run_smoke.sbatch",%s,13,%s,%d:%02d:%02d,%s\n' "$SLURM_JOB_ID" "$TAG" "${ONLY:-sft dpo reft grpo ppo check}" "$(git rev-parse --short HEAD)" "$gpu" $((el/3600)) $((el%3600/60)) $((el%60)) "$([[ $fails == 0 ]] && echo done || echo "$fails failed")" >> "$ACL_S/ledgers/runs_v3.csv"
echo "job wall seconds: $el, failed parts: $fails"; exit $(( fails > 0 ))
