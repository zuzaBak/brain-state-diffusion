#!/bin/bash
#SBATCH --job-name=synth_mouse2
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/synth_mouse2.%j.out
# Table-S2-style experiment: synthetic responses -> image classification (16 response PCs). Resumable.
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python synth_classify.py --mouse mouse2 --ytag _dy16 --seeds 5 --workers 4
