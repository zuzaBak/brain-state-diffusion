#!/bin/bash
#SBATCH --job-name=fig2_sched
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/fig2_sched.%j.out
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/paper_fig2.py ablate --seeds 5 --workers 4 --only x0_linsched,V_linsched,Eps_linsched
