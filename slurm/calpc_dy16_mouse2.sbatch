#!/bin/bash
#SBATCH --job-name=calpc_dy16_m2
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/calpc_dy16_mouse2.%j.out
# per-PC-block temperature calibration (8 blocks, coordinate descent on validation ES), dy16 data
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=128
/scratch/zab2006/conda/envs/hw3/bin/python calibrate_pc.py --mouse mouse2 --ytag _dy16 --seeds 5 --workers 4
