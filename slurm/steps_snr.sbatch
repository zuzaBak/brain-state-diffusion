#!/bin/bash
#SBATCH --job-name=steps_snr
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/steps_snr.%j.out
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/run_experiments.py --only snr --workers 4
