#!/bin/bash
#SBATCH -J pb
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-3
#SBATCH -o logs/slurm-%x-%A.out
cd /data/$USER
export HF_HOME=/data/$USER/hf_cache
PY=/data/$USER/anaconda3/envs/vqa/bin/python
$PY ft_merged2.py eval
