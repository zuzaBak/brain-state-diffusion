#!/bin/bash
#SBATCH --job-name=fig2_abl
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/fig2_ablation.%j.out
# Fig. 2 ablations: x0-diffusion details left open by the paper (DDIM eta, Fourier spacing, x0 clipping, 200 DDIM steps) + GLM checkpoint selection. Resumable.
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
/scratch/zab2006/conda/envs/hw3/bin/python code/paper_fig2.py ablate --seeds 5 --workers 4
python code/paper_fig2.py plot
