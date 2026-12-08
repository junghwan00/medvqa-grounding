#!/usr/bin/bash
#SBATCH -J rmask
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-3
#SBATCH -o logs/slurm-%x-%A.out

PY=${PY:-python}
cd /data/$USER
$PY region_prep.py
$PY region_exp.py llava mask
$PY region_exp.py qwen mask
$PY region_eval.py > region_report_mask_$(date +%m%d_%H%M).txt 2>&1
