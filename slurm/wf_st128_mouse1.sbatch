#!/bin/bash
#SBATCH --job-name=wf_st_mouse1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/wf_st128_mouse1.%j.out
# spatiotemporal widefield: 8 frames x 24x24 -> 128 raw PCs, 16-PC state, trunk width 512
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python run_widefield.py --mouse mouse1 --ytag _st128 --kinds high,mid --seeds 3 --workers 4 --models ImgMean,LinGauss,GaussMLP-noState,GaussMLP,Flow,Diffusion,DiffusionV,DiffusionEps,DiffusionSNR
