#!/bin/bash
#SBATCH -J an
#SBATCH -p batch_ce_ugrad
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH -t 0-0:20
#SBATCH -o logs/slurm-%x-%A.out
cd /data/$USER
DIR=/data/$USER ${PY:-python} analyze_m2.py
