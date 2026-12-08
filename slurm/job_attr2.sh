#!/usr/bin/bash
#SBATCH -J rattr2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH --exclude=moana-u[1-4,8]
#SBATCH -t 0-1
#SBATCH -o logs/slurm-%x-%A.out

export HF_HOME=/data/$USER/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/data/$USER/anaconda3/envs/vqa/bin/python
cd /data/$USER
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv
(while true; do sleep 420; $PY region_eval.py > region_report_attr2_partial.txt 2>&1; done) &
timeout 50m $PY region_exp.py llava attr 200
$PY region_eval.py > region_report_attr2_final.txt 2>&1
