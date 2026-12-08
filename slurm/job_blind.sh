#!/usr/bin/bash
#SBATCH -J blind
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=2
#SBATCH --mem-per-gpu=8G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-0:20
#SBATCH -o logs/slurm-%x-%A.out

PY=${PY:-python}
cd /data/$USER
$PY analyze_blind_slake.py > blind_report_$(date +%m%d_%H%M).txt 2>&1
