#!/usr/bin/bash
#SBATCH -J judge
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 0-8
#SBATCH -o logs/slurm-%x-%A.out

source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate vqa
cd /data/$USER
JUDGE=1 python eval_final.py > report_$(date +%m%d_%H%M).txt 2>&1
