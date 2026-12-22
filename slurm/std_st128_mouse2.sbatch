#!/bin/bash
#SBATCH --job-name=std_st128_m2
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/std_st128_mouse2.%j.out
# internal per-PC standardisation, st128 data, raw-scale scoring
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python run_std.py --mouse mouse2 --ytag _st128 --seeds 3 --workers 4
