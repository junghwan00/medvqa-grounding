#!/usr/bin/bash
#SBATCH -J ftm
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 1-0
#SBATCH -o logs/slurm-%x-%A.out

export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY:-python}
cd /data/$USER
nvidia-smi --query-gpu=name,memory.total --format=csv
export EPOCHS=${EPOCHS:-1} SLAKE_N=${SLAKE_N:-2500} TRAIN_MAX_MIN=${TRAIN_MAX_MIN:-420}
echo "EPOCHS=$EPOCHS SLAKE_N=$SLAKE_N TRAIN_MAX_MIN=$TRAIN_MAX_MIN"
$PY ft_merged.py train && $PY ft_merged.py eval
$PY ft_merged_report.py > ft_merged_report_$(date +%m%d_%H%M).txt 2>&1
