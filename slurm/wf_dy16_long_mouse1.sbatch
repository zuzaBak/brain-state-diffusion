#!/bin/bash
#SBATCH --job-name=wf_long_m1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/wf_dy16_long_mouse1.%j.out
# longer training (30k steps vs 12k) for the main widefield models, 16 response PCs; checks whether SNR-x0 was under-trained
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python run_widefield.py --mouse mouse1 --ytag _dy16 --kinds high,mid --seeds 5 --steps 30000 --workers 4 --models GaussMLP,Flow,DiffusionV,DiffusionEps,DiffusionSNR
