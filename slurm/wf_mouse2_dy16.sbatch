#!/bin/bash
#SBATCH --job-name=wf_mouse2_dy16
#SBATCH --partition=cs
#SBATCH --account=torch_pr_60_general
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=10:00:00
#SBATCH --output=/home/zab2006/DL/project\ 3\ /slurm/wf_mouse2_dy16.%j.out
# Widefield benchmark: mouse2 (response tag _dy16). Resumable (finished jobs are skipped).
cd "/home/zab2006/DL/project 3 " || exit 1
PY=/scratch/zab2006/conda/envs/hw3/bin/python; export PYTHONWARNINGS=ignore
$PY widefield/run_widefield.py --mouse mouse2 --ytag _dy16 --workers 4 --seeds 5
python widefield/analyze_widefield.py mouse2 _dy16
