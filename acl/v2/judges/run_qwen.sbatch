#!/bin/bash
#SBATCH --job-name=v2-judge-qwen
#SBATCH --account=ece
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:H100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --exclude=atl1-1-03-011-28-0
#SBATCH --output=slurm-judge-qwen-%j.out
# Serve Qwen3.8-27B-FP8 with vLLM and judge one input file, in one job on one H100 (S24). Submit from the repository root:
#   sbatch --export=ALL,INPUT=<sheet.csv or replies.jsonl>,SET=shared40,RUNS="1 2" acl/v2/judges/run_qwen.sbatch
# A finished run is skipped, an unfinished one continues. Serving flags and traps are copied from tutoreval/scripts/serve_vllm.sbatch
# (the recipe that works on this cluster). Keep the job off the node that holds your OnDemand session (vLLM then fails with "CUDA-capable
# device(s) is/are busy"): add that node to --exclude. Node 011-28-0 failed cuInit on 2026-11-28 (see run_az4.sbatch).
set -euo pipefail
for bad in ${BAD_NODES:-atl1-1-03-011-28-0}; do       # the --exclude line above is lost when sbatch gets its own --exclude
  case "$(hostname)" in "$bad"|"$bad".*) echo "on $bad, which fails cuInit: not running" >&2; exit 1;; esac
done
ACL_ROOT=${ACL_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}
cd "$ACL_ROOT"
[ -f acl/v2/judges/run_judge.py ] || { echo "ACL_ROOT=$ACL_ROOT is not the repository root" >&2; exit 1; }
INPUT=${INPUT:?set INPUT}; SET=${SET:?set SET}; RUNS=${RUNS:-1}; EXTRA=${EXTRA:-}
QWEN_THINKING=${QWEN_THINKING:-0}
TUTOREVAL=${TUTOREVAL:-/home/hice1/smithani6/tutoreval}                 # env.sh only, read
MODEL_DIR=${MODEL_DIR:-/home/hice1/smithani6/scratch/tutoreval/hf/models/Qwen3.8-27B-FP8}
export QWEN_MODEL_DIR="$MODEL_DIR"          # run_judge.py refuses a server that serves another folder
export QWEN_MODEL=Qwen/Qwen3.8-27B-FP8
export QWEN_REVISION=017b9c7af6b5689d5dd426a76e0bc077eb5ca20a
MAX_MODEL_LEN=${MAX_MODEL_LEN:-32768}     # rubric 11.4k Qwen tokens + item up to about 3k + answer (1.5k, or 8k with thinking)
MAX_NUM_SEQS=${MAX_NUM_SEQS:-256}         # hybrid model: the default 1024 needs more Mamba cache blocks than fit
PORT=${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}
SERVE_WAIT=${SERVE_WAIT:-3600}

# shellcheck disable=SC1091
source "$TUTOREVAL/scripts/env.sh"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1

# The bytes on disk are the pin: every downloaded file must carry the pinned commit.
n=$(head -qn1 "$MODEL_DIR"/.cache/huggingface/download/*.safetensors.metadata | sort -u | tr '\n' ' ')
[ "$n" = "$QWEN_REVISION " ] || { echo "weights are not (only) revision $QWEN_REVISION: $n" >&2; exit 1; }
QWEN_VLLM_VERSION=$(python -c 'from importlib.metadata import version; print(version("vllm"))'); export QWEN_VLLM_VERSION

JOBCACHE="/tmp/${USER}_vllm_${SLURM_JOB_ID:-$$}"      # node-local, per job: concurrent jobs sharing $HOME caches crash each other
export TORCHINDUCTOR_CACHE_DIR="$JOBCACHE/inductor" TRITON_CACHE_DIR="$JOBCACHE/triton" VLLM_CACHE_ROOT="$JOBCACHE/vllm"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$VLLM_CACHE_ROOT"
CU13="$ENV_PREFIX/lib/python3.12/site-packages/nvidia/cu13"
if [ -x "$CU13/bin/nvcc" ]; then export CUDA_HOME="$CU13" PATH="$CU13/bin:$PATH"; fi
export VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_BLOCKSCALE_FP8_GEMM_FLASHINFER=0

SERVE_ARGS=(); JUDGE_ARGS=()
if [ "$QWEN_THINKING" = 1 ]; then SERVE_ARGS+=(--reasoning-parser qwen3); JUDGE_ARGS+=(--qwen-thinking); fi

setsid vllm serve "$MODEL_DIR" --served-model-name "$QWEN_MODEL" --port "$PORT" --host 127.0.0.1 --dtype auto \
  --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" --gpu-memory-utilization 0.90 --seed 0 "${SERVE_ARGS[@]}" &
SERVE_PID=$!
cleanup() { kill -TERM -"$SERVE_PID" 2>/dev/null || true; sleep 10; kill -KILL -"$SERVE_PID" 2>/dev/null || true; rm -rf "$JOBCACHE"; }
trap cleanup EXIT
for ((i = 0; i < SERVE_WAIT; i += 10)); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && break
  kill -0 "$SERVE_PID" 2>/dev/null || { echo "vLLM exited before the port opened" >&2; exit 1; }
  sleep 10
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server not healthy after ${SERVE_WAIT}s" >&2; exit 1; }

export QWEN_BASE_URL="http://127.0.0.1:$PORT/v1"
rc=0
for r in $RUNS; do
  if [ -s "acl/v2/judges/judge_qwen_${SET}_r${r}.jsonl" ]; then echo "run $r is finished, skipping"; continue; fi
  # shellcheck disable=SC2086
  python acl/v2/judges/run_judge.py --provider qwen --input "$INPUT" --set "$SET" --run "$r" "${JUDGE_ARGS[@]}" $EXTRA || rc=$?
done
exit $rc
