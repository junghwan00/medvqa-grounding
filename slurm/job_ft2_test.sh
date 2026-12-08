#!/bin/bash
#SBATCH -J ft2t
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-2
#SBATCH -o logs/slurm-%x-%A.out
# 시험: 방법 1(40개) -> 방법 2(40개) -> SLAKE 질문만(10개) -> 평가(6개). 속도(샘플당 초)를 확인하는 용도
cd /data/$USER
export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
DEBIAS=1 SLAKE_N=60 $PY ft_merged2.py train 40
REWEIGHT=open SLAKE_N=60 $PY ft_merged2.py train 40
USE_RAD=0 $PY ft_merged2.py qonly 10
DEBIAS=1 $PY ft_merged2.py eval 6
