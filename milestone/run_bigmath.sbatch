#!/bin/bash
#SBATCH -J bigmath
#SBATCH --gres=gpu:h200:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 8:00:00
#SBATCH -o bigmath_%j.log
cd "$HOME/Conversational AI/Project/milestone"
module load anaconda3
eval "$(conda shell.bash hook)"
conda activate ~/scratch/envs/cai
export HF_HUB_CACHE=~/scratch/hf_cache
export HF_DATASETS_CACHE=~/scratch/hf_datasets
nvidia-smi
python -c "import torch,sys; ok=torch.cuda.is_available(); print('cuda', ok); sys.exit(0 if ok else 1)" || exit 1
python -u bigmath_screen.py 100
