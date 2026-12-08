#!/usr/bin/bash
#SBATCH -J thr
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=4
#SBATCH --mem-per-gpu=16G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-1
#SBATCH -o logs/slurm-%x-%A.out
PY=/data/$USER/anaconda3/envs/vqa/bin/python
cd /data/$USER
$PY thr.py > thr_report_$(date +%m%d_%H%M).txt 2>&1
