#!/bin/bash
# Creates the pinned project environment, once per account. Run from anywhere on a PACE-ICE login or compute node (needs internet, no GPU):
#   bash acl/v2/env/setup_env.sh
# Where: $TUTOR_ENV, default ~/scratch/conda/envs/tutor. The home folder gets under 1 MB.
# Needs about 8 GB there and about 3 minutes on a fast disk, allow 20 on scratch (check your quota with pace-quota first). No GPU is used.
# A finished environment is left alone, one whose installation stopped is continued: run the same command again.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV=${TUTOR_ENV:-$HOME/scratch/conda/envs/tutor}
ACL_S=${ACL_S:-$HOME/scratch/Abstention}
MARK=$ENV/tutor_env_ok
want=$(sha256sum < "$HERE/requirements_v3.txt" | cut -c1-64)
export PYTHONNOUSERSITE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
unset PYTHONPATH PYTHONHOME || true

if [[ -f $MARK && $(cat "$MARK") == "$want" ]]; then
  echo "environment already there: $ENV"
else
  if [[ -e $ENV && ! -f $ENV/tutor_env_started ]]; then echo "$ENV exists and is not from this script, or conda was interrupted while making it. Delete that folder if it is yours and unused, or set TUTOR_ENV to another one." >&2; exit 1; fi
  if [[ ! -e $ENV ]] && ! command -v conda > /dev/null; then
    set +eu                                                     # /etc/profile and module are not written for set -eu
    type module > /dev/null 2>&1 || source /etc/profile
    module load anaconda3
    set -eu
    command -v conda > /dev/null || { echo "no conda: run 'module load anaconda3' and try again" >&2; exit 1; }
  fi
  mkdir -p "$(dirname "$ENV")"
  pkgs=$(mktemp -d); trap 'rm -rf "$pkgs"' EXIT                 # conda's download cache would go to the home folder
  export CONDA_PKGS_DIRS=$pkgs
  if [[ ! -e $ENV ]]; then
    conda create -y -q -p "$ENV" --override-channels -c conda-forge python=3.12 pip
    touch "$ENV/tutor_env_started"
  fi
  "$ENV/bin/python" -m pip install -q --no-deps -r "$HERE/requirements_v3.txt"
fi

mkdir -p "$ACL_S"/v3/{data,runs,replies,scores} "$ACL_S"/ledgers "$ACL_S"/private
chmod 700 "$ACL_S/private"
[[ -s $ACL_S/ledgers/runs_v3.csv ]] || echo "job_id,agent,purpose,command,commit,seed,gpu,elapsed,status" > "$ACL_S/ledgers/runs_v3.csv"

"$ENV/bin/python" - <<'PY'
import importlib
for m in ("torch", "transformers", "peft", "trl", "pyreft", "accelerate", "datasets", "sympy", "scipy", "sklearn", "matplotlib", "yaml", "anthropic", "pytest"):
    print(f"{m:13s}", getattr(importlib.import_module(m), "__version__", "ok"))
PY
echo "$want" > "$MARK"
echo "done: $ENV ($(du -sh "$ENV" | cut -f1))"
echo "next, in every new shell: source $HERE/activate.sh"
