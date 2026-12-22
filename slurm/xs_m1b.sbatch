#!/bin/bash
#SBATCH --job-name=xs_m1b
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/xs_m1b.%j.out
# x0 diffusion hybrid
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python run_x0hybrid.py --mouse mouse1 --kinds low high40 --workers 4 --alphas 0.25 0.5 0.75 1.0
