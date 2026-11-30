# Source this in every new shell, from any folder:  source acl/v2/env/activate.sh
# The sbatch files source it too, through ACL_ENV. Sahil's older ~/scratch/acl_env.sh is not needed.
#   R = this clone, S = ACL_S = your own project folder in scratch (default ~/scratch/Abstention), model offline from the course cache
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd); export R
export TUTOR_ENV=${TUTOR_ENV:-$HOME/scratch/conda/envs/tutor}
export ACL_S=${ACL_S:-$HOME/scratch/Abstention}
export S=$ACL_S ACL_ENV=$R/acl/v2/env/activate.sh
export ACL_PY=$TUTOR_ENV/bin/python ACL_TRAIN_PY=$TUTOR_ENV/bin/python
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false
case ":$PATH:" in *":$TUTOR_ENV/bin:"*) ;; *) export PATH=$TUTOR_ENV/bin:$PATH ;; esac
model_env () {
  export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
  export HF_HUB_OFFLINE=1 HF_LOCAL_FILES_ONLY=1 TRANSFORMERS_OFFLINE=1
  export MODEL_ID=meta-llama/Llama-3.1-8B-Instruct MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
}
data_env () {
  export HF_HOME=$HOME/scratch/hf_home
  unset HF_HUB_OFFLINE HF_LOCAL_FILES_ONLY TRANSFORMERS_OFFLINE
}
model_env
[ -x "$ACL_PY" ] || echo "no environment at $TUTOR_ENV: run bash $R/acl/v2/env/setup_env.sh" >&2
