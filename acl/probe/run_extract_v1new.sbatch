#!/bin/bash
#SBATCH -J acl-s2b
#SBATCH -p coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o slurm-s2b-%j.out
# S2b step 6: hidden states for the NEW items_v1 turns only (Rx turns + every turn of the
# replacement problems), P0/P1/P2, into NEW files states_llama_v1new_P{0,1,2}.npz.
# The v0 files states_llama_P{0,1,2}.npz are never written (extract_states.py refuses to
# overwrite any existing states_llama_v1new_* file, and the tag differs from "llama").
# PAID GPU RUN: needs Sahil's approval. Submit from anywhere:
#   sbatch acl/probe/run_extract_v1new.sbatch
#   sbatch --export=ALL,REPO=/path/to/checkout acl/probe/run_extract_v1new.sbatch
# -p coe-gpu is required: without a partition the --exclude is silently replaced (AZ2 finding).
set -euo pipefail
ACL_ROOT=${ACL_ROOT:-$SLURM_SUBMIT_DIR}   # repository root: submit from there, or export ACL_ROOT
source "${ACL_ENV:-$HOME/scratch/acl_env.sh}" && model_env
REPO=${REPO:-$ACL_ROOT}
ITEMS=${ITEMS:-acl/items/items_v1.jsonl}
OUT=${OUT:-${ACL_STATES:-$HOME/scratch/Abstention/states}}
cd "$REPO"
hostname; nvidia-smi -L; git rev-parse HEAD
test -f "$ITEMS" || { echo "missing $ITEMS (items_v1 not final yet?)"; exit 1; }

# 1. New turns. S3 checks inside: one last-token id, no NaN/inf, 5 reruns within 1e-3, n_prompts.
$ACL_PY -u acl/probe/extract_states.py --items "$ITEMS" \
    --turn-ids acl/items/items_v1_new_turn_ids.txt --file-tag llama_v1new --out "$OUT"

# 2. Join check (informational): 6 surviving v0 turns re-extracted into a throwaway tag and
#    compared with the v0 files, so the new states can be pooled with the v0 ones.
rm -f "$OUT"/states_llama_v1check_P{0,1,2}.npz
$ACL_PY -u acl/probe/extract_states.py --items "$ITEMS" \
    --turn-ids acl/items/items_v1_v0check_turn_ids.txt --file-tag llama_v1check --out "$OUT" --reruns 2
$ACL_PY - "$OUT" <<'EOF'
import sys, numpy as np
out = sys.argv[1]
worst = 0.0
for P in ("P0", "P1", "P2"):
    a, b = np.load(f"{out}/states_llama_v1check_{P}.npz"), np.load(f"{out}/states_llama_{P}.npz")
    pos = {t: i for i, t in enumerate(b["turn_id"])}
    for i, t in enumerate(a["turn_id"]):
        j = pos[t]
        assert a["prompt_text"][i] == b["prompt_text"][j], f"prompt text differs for {t} {P}"
        worst = max(worst, float(np.abs(a["H"][i].astype(np.float32) - b["H"][j].astype(np.float32)).max()))
print(("PASS" if worst <= 1e-3 else "WARN") + f" v0_join_check: max abs diff vs v0 files over "
      f"{len(a['turn_id'])} turns x 3 prompts = {worst:.2e} (identical prompt texts)")
EOF
rm -f "$OUT"/states_llama_v1check_P{0,1,2}.npz acl/configs/extract_llama_v1check.json
