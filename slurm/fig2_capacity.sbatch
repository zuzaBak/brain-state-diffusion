#!/bin/bash
#SBATCH --job-name=fig2_cap
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/fig2_capacity.%j.out
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
V=$(python3 -c "print(','.join(f'cap_{m}_w{w}' for m in ('x0','snr','V') for w in (32,64,256)))")
/scratch/zab2006/conda/envs/hw3/bin/python code/paper_fig2.py ablate --seeds 3 --workers 4 --only $V
