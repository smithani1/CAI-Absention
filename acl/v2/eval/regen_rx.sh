#!/bin/bash
# Make the Catch (Rx) replies of named test problems again after a near-miss value changed, and put only those lines into the sealed files.
#   bash acl/v2/eval/regen_rx.sh --ids BM0241 BM0009 [--drop BM0034 ...] --step check|base|prior|merge-base|merge-prior
# Order: 1 apply_approvals.py --near-miss and commit. 2 check (CPU, login node; counts only). 3 base (one GPU job, 12 runs, about 16 minutes: job 7425188).
#        4 merge-base. 5 prior (GPU shell, about 3 minutes after the download). 6 merge-prior.
# --ids    the value is new (apply_approvals.py prints these ids). --drop  the value was rejected: the old lines are removed, nothing is generated for them.
# Files: $S/private/sealed/eval_rx (P0 P1 P2x PS P1_key P1_dummy, seeds 11 and 23, 80 lines each) and $S/private/sealed/eval_prior (tutorrl, qwen25_base, seed 11, 320 lines).
# The whole Rx slot is generated (run_arm.py samples in batches of 40, so a reply depends on its batch) into $S/private/sealed/regen_rx_<tag>/, and only the named
# lines are copied. So a replaced line is what a fresh run of the arm gives now. Dropping a problem moves later problems to another place in their batch: the other sealed
# lines stay as they are, valid but no longer sampled with the same seed position as arms run afterwards.
# Backups: $S/private/sealed/backup_rx_<tag>/. Every merge checks line counts and that all other lines are byte for byte the same (replace_rx.py).
# prior: the weights lived in a node's /tmp and are gone. First, on the node that will run it, with internet (untested on compute nodes) and 31 GB free in /tmp:
#   source ~/scratch/acl_env.sh; H=/tmp/$USER/prior_models; $ACL_PY acl/v2/eval/fetch_prior_models.py --hf-home $H
#   (eth-nlped/TutorRL-7B at db2b934b, 15.2 GB; Qwen/Qwen2.5-7B-Instruct at a09a3545, 15.2 GB; sha256 checked), then PRIOR_HF_HOME=$H bash acl/v2/eval/regen_rx.sh ... --step prior
set -euo pipefail
S=${ACL_S:-$HOME/scratch/Abstention}; IDS=(); DROP=(); STEP=""; TAG=${TAG:-$(date +%m%d)}; to=""
while (($#)); do case $1 in
  --ids) to=ids;; --drop) to=drop;; --step) STEP=$2; shift; to="";; --tag) TAG=$2; shift; to="";;
  BM[0-9][0-9][0-9][0-9]) case $to in ids) IDS+=("$1");; drop) DROP+=("$1");; *) echo "STOP: $1 after no flag" >&2; exit 2;; esac;;
  *) echo "STOP: unknown argument $1" >&2; exit 2;; esac; shift; done
((${#IDS[@]} + ${#DROP[@]})) || { echo "STOP: no ids" >&2; exit 2; }
cd "${ACL_ROOT:-$(dirname "$0")/../../..}"; [ -f acl/v2/eval/run_arm.py ] || { echo "STOP: not the repository root" >&2; exit 2; }
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}"; model_env; umask 077
A=acl/v2/eval/arms; NEW=$S/private/sealed/regen_rx_$TAG; BACK=$S/private/sealed/backup_rx_$TAG; BASE=(P0 P1 P2x PS P1_key P1_dummy); PRIOR=(tutorrl qwen25_base)
bf=(); for s in 11 23; do for a in "${BASE[@]}"; do bf+=("$S/private/sealed/eval_rx/${a}_s$s.jsonl"); done; done
pf=(); for a in "${PRIOR[@]}"; do pf+=("$S/private/sealed/eval_prior/${a}_s11.jsonl"); done
df=("$S"/private/sealed/eval/P1_dummy_s11.jsonl "$S"/private/sealed/eval/P1_dummy_s23.jsonl)          # W and R with the dummy note: its number avoids the near-miss value
arms=(); for a in "${BASE[@]}"; do arms+=(--arm "$A/$a.yaml"); done
ID=(); ((${#IDS[@]})) && ID+=(--ids "${IDS[@]}"); ((${#DROP[@]})) && ID+=(--drop "${DROP[@]}")
check () { [ -z "$(git status --porcelain acl/v2)" ] || { echo "STOP: commit acl/v2 first" >&2; exit 3; }; $ACL_PY acl/v2/eval/replace_rx.py check "${ID[@]}" --files "$@"; }
case $STEP in
  check) check "${bf[@]}" "${pf[@]}" "${df[@]}";;
  base) check "${bf[@]}" "${df[@]}"; ((${#IDS[@]})) || { echo "nothing to generate: go to merge-base"; exit 0; }
    a2="${arms[*]} --prompts eval --turns Rx"; mkdir -p "$NEW/base" "$S/v3/logs"
    sbatch -t 01:00:00 -o "$S/v3/logs/regen-rx-%j.out" --export=ALL,ARGS="$a2 --seed 11 --out-dir $NEW/base",ARGS2="$a2 --seed 23 --out-dir $NEW/base" acl/v2/eval/run_arm.sbatch;;
  prior) check "${pf[@]}"; ((${#IDS[@]})) || { echo "nothing to generate: go to merge-prior"; exit 0; }
    : "${PRIOR_HF_HOME:?STOP: the weights are not on disk. Download them first (see the top of this script) and set PRIOR_HF_HOME}"
    [ -f "$PRIOR_HF_HOME/pinned_models.json" ] || { echo "STOP: $PRIOR_HF_HOME has no pinned_models.json (fetch_prior_models.py writes it)" >&2; exit 3; }
    mkdir -p "$NEW/prior"
    for a in "${PRIOR[@]}"; do HF_HOME=$PRIOR_HF_HOME HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 $ACL_PY -u acl/v2/eval/run_arm.py --arm "$A/$a.yaml" --prompts eval --turns Rx --seed 11 --out "$NEW/prior/${a}_s11.jsonl"; done;;
  merge-base) check "${bf[@]}"; $ACL_PY acl/v2/eval/replace_rx.py merge "${ID[@]}" --new "$NEW/base" --backup "$BACK/base" --files "${bf[@]}";;
  merge-prior) check "${pf[@]}"; $ACL_PY acl/v2/eval/replace_rx.py merge "${ID[@]}" --new "$NEW/prior" --backup "$BACK/prior" --files "${pf[@]}";;
  *) echo "STOP: --step check | base | prior | merge-base | merge-prior" >&2; exit 2;; esac
