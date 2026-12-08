#!/usr/bin/bash
#SBATCH -J slake
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-6
#SBATCH -o logs/slurm-%x-%A.out

PY=${PY:-python}
cd /data/$USER
$PY run_slake.py llava
$PY run_slake.py qwen
$PY eval_slake.py > slake_report_$(date +%m%d_%H%M).txt 2>&1
