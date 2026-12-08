#!/bin/bash
#SBATCH -J qonly
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-4
#SBATCH -o logs/slurm-%x-%A.out
# 방법 2 준비: SLAKE 학습 주관식 문제의 '질문만' 답 (한 번만)
cd /data/$USER
export HF_HOME=/data/$USER/hf_cache
PY=${PY:-python}
$PY ft_merged2.py qonly
