#!/bin/bash
#SBATCH --job-name=ex_m2_f0.25
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/ex_m2_f0.25.%j.out
# run_extra: pre-specified hybrid follow-ups
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python run_extra.py --mouse mouse2 --kind low --frac 0.25 --workers 4
