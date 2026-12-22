#!/bin/bash
#SBATCH --job-name=ngf_band
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/ngf_band.%j.out
# follow-up: band
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/exp_nongauss_followup.py --part band --workers 4
