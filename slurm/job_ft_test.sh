#!/usr/bin/bash
#SBATCH -J ftm_test
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-1
#SBATCH -o logs/slurm-%x-%A.out

export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
cd /data/$USER
nvidia-smi --query-gpu=name,memory.total --format=csv
SLAKE_N=60 $PY ft_merged.py train 40
$PY ft_merged.py eval 6
