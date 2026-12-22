#!/bin/bash
#SBATCH --job-name=ab_m2b
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/ab_m2b.%j.out
# hybrid ablation
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
for k in low high40; do /scratch/zab2006/conda/envs/hw3/bin/python run_ablate.py --mouse mouse2 --kind $k --workers 4; done
