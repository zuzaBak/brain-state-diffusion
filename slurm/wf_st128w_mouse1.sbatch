#!/bin/bash
#SBATCH --job-name=wf_st128w_m1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/wf_st128w_mouse1.%j.out
# ablation: per-PC whitened 128-d responses (every PC unit variance) vs raw-scaled (_st128)
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python run_widefield.py --mouse mouse1 --ytag _st128w --kinds high --seeds 3 --workers 4 --models ImgMean,LinGauss,GaussMLP,Flow,Diffusion,DiffusionV,DiffusionEps,DiffusionSNR
