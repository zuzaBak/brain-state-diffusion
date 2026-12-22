#!/bin/bash
#SBATCH --job-name=fig2_valcrps
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/fig2_valcrps.%j.out
# leak-free checkpoint selection (observed-data validation CRPS) for all diffusion variants + GLM, 5 seeds
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/paper_fig2.py ablate --seeds 5 --workers 4 --only vc_x0,vc_snr,vc_V,vc_eps,glm_valcrps
