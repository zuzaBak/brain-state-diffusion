#!/bin/bash
#SBATCH --job-name=ngf_steps_k
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/ngf_steps_k.%j.out
# follow-up: steps,k
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/exp_nongauss_followup.py --part steps,k --workers 4
