#!/bin/bash
#SBATCH -J ft2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%x-%A.out
# 사용: sbatch -J m1 --export=ALL,DEBIAS=1 job_ft2.sh   (환경변수는 --export 로 넘김)
cd /data/$USER
export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
export EPOCHS=${EPOCHS:-2} TRAIN_MAX_MIN=${TRAIN_MAX_MIN:-2700}
echo "설정: EPOCHS=$EPOCHS USE_RAD=${USE_RAD:-1} DEBIAS=${DEBIAS:-0} REWEIGHT=${REWEIGHT:-}"
$PY ft_merged2.py train && $PY ft_merged2.py eval
