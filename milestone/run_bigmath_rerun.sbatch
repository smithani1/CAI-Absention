#!/bin/bash
#SBATCH -J bigmath1024
#SBATCH --gres=gpu:h200:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH -o bigmath_rerun_%j.txt
cd ~/scratch/CAI-Absention/milestone
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate ~/scratch/envs/cai
export HF_HUB_CACHE=~/scratch/hf_cache HF_LOCAL_FILES_ONLY=1
export MODEL_REVISION=0e9e39f249a16976918f6564b8830bc894c89659
nvidia-smi
python -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda', ok); sys.exit(0 if ok else 1)" || exit 1
python -u bigmath_rerun.py archive/bigmath/bigmath_screen.jsonl 1024
