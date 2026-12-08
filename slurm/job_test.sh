#!/usr/bin/bash
#SBATCH -J rtest
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-1
#SBATCH -o logs/slurm-%x-%A.out

export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/$USER/anaconda3/envs/vqa/bin/python
cd /data/$USER
nvidia-smi --query-gpu=name,memory.total --format=csv
$PY region_exp.py llava mask 5
$PY region_exp.py qwen mask 5
$PY region_exp.py llava attr 2
$PY region_exp.py qwen attr 2
$PY -c "import pandas as pd,glob
for f in sorted(glob.glob('slake_region_*_test.csv')): print(f); print(pd.read_csv(f).head(5).to_string())"
