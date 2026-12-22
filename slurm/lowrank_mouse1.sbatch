#!/bin/bash
#SBATCH --job-name=lowrank_m1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/lowrank_mouse1.%j.out
# heteroscedastic low-rank+diag full-covariance Gaussian baseline (MLP mean), 128-PC (width 512) and 16-PC (width 128) data
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore
P=/scratch/zab2006/conda/envs/hw3/bin/python
WF_WIDTH=512 $P run_widefield.py --mouse mouse1 --ytag _st128 --kinds high,mid --seeds 3 --workers 4 --models LowRankGauss
$P run_widefield.py --mouse mouse1 --ytag _dy16 --kinds high,mid --seeds 5 --workers 4 --models LowRankGauss
