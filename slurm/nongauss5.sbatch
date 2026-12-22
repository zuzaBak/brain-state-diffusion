#!/bin/bash
#SBATCH --job-name=nongauss5
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/nongauss5.%j.out
# non-Gaussian extension: 5 seeds, 5 separations, plus MDN control
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/exp_nongauss.py --seps 0,0.25,0.5,0.75,1.0 --seeds 5 --workers 4
