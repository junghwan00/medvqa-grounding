#!/usr/bin/bash
#SBATCH -J rattr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-4
#SBATCH -o logs/slurm-%x-%A.out

PY=${PY:-python}
cd /data/$USER
$PY region_exp.py llava attr 200
$PY region_exp.py qwen attr 200
$PY region_eval.py > region_report_attr_$(date +%m%d_%H%M).txt 2>&1
