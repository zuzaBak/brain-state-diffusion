#!/bin/bash
#SBATCH --job-name=prep_st_mouse1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/prep_st_mouse1.%j.out
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
/scratch/zab2006/conda/envs/hw3/bin/python prep_st.py mouse1 128 16
