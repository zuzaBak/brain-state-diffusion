#!/bin/bash
#SBATCH --job-name=calpc_st128_m1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/calpc_st128_mouse1.%j.out
# per-PC-block temperature calibration (8 blocks, coordinate descent on validation ES), st128 data
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python calibrate_pc.py --mouse mouse1 --ytag _st128 --seeds 3 --workers 4
