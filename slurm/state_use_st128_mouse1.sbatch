#!/bin/bash
#SBATCH --job-name=state_use_st128_m1
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=10:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/state_use_st128_mouse1.%j.out
# high-dim (128 response PCs, 16-PC state) analogue; width 512 to match wf_st128. Resumable.
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
/scratch/zab2006/conda/envs/hw3/bin/python state_use.py --mouse mouse1 --ytag _st128 --seeds 3 --workers 4
