#!/usr/bin/bash
#SBATCH -J ft
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=32G
#SBATCH -p batch_ce_ugrad
#SBATCH -t 1-12
#SBATCH -o logs/slurm-%x-%A.out

source /data/$USER/anaconda3/etc/profile.d/conda.sh
conda activate vqa
cd /data/$USER
export SPLIT_MODE=image EPOCHS=5
echo "SEED=$SEED DEBIAS=$DEBIAS REWEIGHT=$REWEIGHT EPOCHS=$EPOCHS"
python ft_debias2.py train && python ft_debias2.py eval
