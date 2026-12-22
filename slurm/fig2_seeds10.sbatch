#!/bin/bash
#SBATCH --job-name=fig2_s10
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/fig2_seeds10.%j.out
# seeds 5-9 for the main Fig. 2 comparison (10 seeds total)
cd "/home/zab2006/DL/project 3 " || exit 1
export PYTHONWARNINGS=ignore
P=/scratch/zab2006/conda/envs/hw3/bin/python
$P code/paper_fig2.py run --seeds 10 --workers 4
$P code/paper_fig2.py ablate --seeds 10 --workers 4 --only DiffusionEps,x0_w_snr,x0_w_snr1,glm_final
