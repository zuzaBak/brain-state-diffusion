#!/bin/bash
#SBATCH --job-name=state_use_mouse2
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/state_use_mouse2.%j.out
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python state_use.py --mouse mouse2 --seeds 5 --workers 4
