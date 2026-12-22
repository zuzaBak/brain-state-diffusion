#!/bin/bash
# Sequential queue of extension experiments (2 CPU cores): each stage uses --workers 2. Every stage is resumable; a failure does not block later stages.
cd "$(dirname "$0")"; PY=/scratch/zab2006/conda/envs/hw3/bin/python; export PYTHONWARNINGS=ignore
echo "[$(date +%T)] stage 1: non-Gaussian (bimodal) response";  $PY code/exp_nongauss.py --workers 2 --seps 0,0.5,1.0 --seeds 3 > results/nongauss_run.log 2>&1
echo "[$(date +%T)] stage 2: widefield mouse2 (6 PCs)";           $PY widefield/run_widefield.py --mouse mouse2 --workers 2 --seeds 5 > widefield/results/widefield_mouse2_run.log 2>&1; python widefield/analyze_widefield.py mouse2 >/dev/null 2>&1
echo "[$(date +%T)] stage 3: widefield mouse1 (16 whitened PCs)"; $PY widefield/run_widefield.py --mouse mouse1 --ytag _dy16 --workers 2 --seeds 5 > widefield/results/widefield_mouse1_dy16_run.log 2>&1; python widefield/analyze_widefield.py mouse1 _dy16 >/dev/null 2>&1
echo "[$(date +%T)] stage 4: widefield mouse2 (16 whitened PCs)"; $PY widefield/run_widefield.py --mouse mouse2 --ytag _dy16 --workers 2 --seeds 5 > widefield/results/widefield_mouse2_dy16_run.log 2>&1; python widefield/analyze_widefield.py mouse2 _dy16 >/dev/null 2>&1
echo "[$(date +%T)] all stages done"
