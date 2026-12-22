#!/bin/bash
#SBATCH --job-name=calib_st128_m2
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/calib_st128_mouse2.%j.out
# post-hoc temperature calibration test (global scalar fit on validation trials), st128 data
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python calibrate.py --mouse mouse2 --ytag _st128 --seeds 3 --workers 4
