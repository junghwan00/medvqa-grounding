#!/usr/bin/bash
#SBATCH -J cdec
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-3
#SBATCH -o logs/slurm-%x-%A.out
PY=/data/$USER/anaconda3/envs/vqa/bin/python
cd /data/$USER
$PY cd.py
$PY cd_sum.py > cd_report_$(date +%m%d_%H%M).txt 2>&1
