#!/bin/bash
#SBATCH --job-name=std_a075
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/std_a075.%j.out
# standardisation-strength sweep (alpha=0.75), both mice
cd "/home/zab2006/DL/project 3 /widefield" || exit 1
export PYTHONWARNINGS=ignore WF_WIDTH=512
for m in mouse1 mouse2; do
  /scratch/zab2006/conda/envs/hw3/bin/python run_std.py --mouse $m --ytag _st128 --seeds 3 --workers 4 --alpha 0.75 --out results/std_alpha0.75.jsonl
done
