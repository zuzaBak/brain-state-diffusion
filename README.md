# Missing state–stimulus combinations: diffusion vs. simpler generative models

Small-scale reproduction + extension of *"Inferring how internal brain state shapes neural responses with
state-dependent diffusion models"* (BrainStateDiff, NeurIPS 2026): the paper's synthetic benchmark (Appendix A) and a
downscaled version of its widefield V1 experiment on public data (DANDI 002040, two mice).
Course project 3 (Deep Learning, Fall 2026).

## Overview
The brain's response to an image depends on its internal state (for example, how alert the animal is). Experiments cannot
record every image in every state, so some state–stimulus pairings are always missing. The BrainStateDiff paper proposes a
diffusion model to fill in those gaps.

**Our question:** when a state–stimulus pairing was never seen in training, does a diffusion model predict the distribution of
responses better than simpler generative models? If not, what does help?

**Approach**
1. Reproduce the paper's synthetic benchmark, where the true response distribution is known.
2. Compare the paper's diffusion model with a GLM, a Gaussian network, flow matching, and diffusion with other training targets.
3. Repeat the comparison on real widefield recordings from mouse visual cortex (two mice, 78 natural images), holding out a range of brain states for every image.
4. Test our extension, a **hybrid**: a linear model predicts the mean response and a neural model learns the distribution of what is left over.

![Workflow on the real recordings](figures/fig0_workflow.png)
*Workflow on real data. (a) Public widefield recordings of mouse V1. (b) Each trial gives a state (from the last 5 pre-stimulus frames), a stimulus and a response. (c) For every image, one range of states is never trained on and is used for testing. (d) Plain and hybrid models are scored on those held-out pairings. Schematic, not data. Created with BioRender.*

**Main findings**
- We only partly reproduced the paper. Our version of its x0-prediction diffusion model gives samples with too little spread, and it does not beat the GLM in the missing region under the paper's Figure 2 protocol.
- Changing only the training target (v- or eps-prediction) fixes most of the spread problem and brings diffusion level with flow matching.
- On real data, diffusion has no clear advantage over simpler models.
- The hybrid helps most when the model must extrapolate to unseen states. It beat the plain model in all 12 comparisons on state ranges not used for earlier choices, and the linear state term is what drives the gain.
- The gain also holds when a second state axis is held out, but it disappears with only 10% of the training trials.

### The synthetic task
![True and predicted mean and standard deviation for each model](figures/fig_surfaces.png)
*Mean (top) and standard deviation (bottom) of the response for every state and stimulus. Pairings between the dashed lines are never seen in training. The paper-style model ("Diffusion") recovers the mean but its standard deviation is too low (dark areas).*

### Synthetic benchmark
![Error of each model in the observed and missing areas](figures/fig_main_mae.png)
*Error on observed and missing pairings, 5 seeds, lower is better (KL is on a log scale). Pale bars are the observed area, saturated bars the missing area. The dashed line is the best score possible with 64 samples.*

### Real data: linear mean + neural residual
![Plain and hybrid models on held-out brain states](widefield/figures/fig_hybrid_newsplit.png)
*Energy score on held-out pairings, mean of 5 seeds. The hybrid (blue) beats the plain model (orange) every time; trial-bootstrap 95% intervals for the difference exclude 0. The axis does not start at zero. Made by `widefield/plot_hybrid.py`.*

### When does a richer distribution matter?
![Error as the true response becomes bimodal](figures/fig_nongauss.png)
*Synthetic responses with two increasingly separate modes, 5 seeds. Models limited to one Gaussian (GLM, GaussMLP) fall behind as the modes separate. Flow, v/eps diffusion and a mixture density network (MDN) cope much better.*

### Limitations
- The real-data experiments are scaled down: two mice, PCA features instead of the paper's pretrained latents, and CPU-size networks.
- Our Figure 2 numbers do not match the paper's exactly, and some protocol details had to be guessed.
- The hybrid needs enough data: at 10% of the training trials it is no better, and sometimes worse, than the plain model.
- The hybrid was developed on the `high` and `mid` splits. Of the later test ranges, only `low` is fully separate from those; `high40` overlaps `high`.

Detailed results for every experiment follow the setup instructions below.

## Setup
Python 3.11, CPU only (no GPU was used).
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
The synthetic experiments need no data. For the widefield experiments, download the six NWB files (about 9.4 GB) of
[DANDI 002040](https://dandiarchive.org/dandiset/002040) into one folder, named `mouse1_train.nwb`, `mouse1_val.nwb`, `mouse1_test.nwb` and the same for `mouse2`. Then:
```bash
export WF_DATA=/path/to/that/folder
for m in mouse1 mouse2; do python widefield/prep_st.py $m 128 16; done   # 128 response PCs, 16 state PCs
```

## Reproduce the main results
All run scripts are resumable: finished runs listed in the matching `.jsonl` are skipped. To retrain from scratch, move the saved `.jsonl` files away first.
```bash
# Synthetic benchmark and Figure 2 replication
python code/run_experiments.py --workers 2 && python code/analyze.py
python code/paper_fig2.py run --seeds 5 && python code/paper_fig2.py plot

# Widefield, 128 PCs: plain models vs linear mean + neural residual ("hybrid")
export WF_WIDTH=512
cd widefield
for m in mouse1 mouse2; do
  for k in high mid;   do python confirm_std.py --mouse $m --kind $k; python run_residual.py --mouse $m --kind $k; done
  for k in low high40; do python run_newsplit.py --mouse $m --kind $k; done
  for k in pc2high pc2low; do python run_extra.py --mouse $m --kind $k; done
  for f in 0.1 0.25 0.5; do python run_extra.py --mouse $m --kind low --frac $f; done
  for k in high mid low high40; do python run_ablate.py --mouse $m --kind $k; done
done
python analyze_confirm.py; python analyze_residual.py; python analyze_newsplit.py; python analyze_ablate.py; python analyze_extra.py
```
Report figures: python make_figures.py . report_figures (all except the workflow schematic, made with BioRender)

The sections below give the command, settings and number of seeds for every other experiment.

**Compute:** NYU HPC CPU nodes, 4 cores and 24 GB per Slurm job for the 128-PC runs (`slurm/*.sbatch` are the exact job files, with our cluster paths). One 128-PC model takes about 2 min (GaussMLP) to 10 min (Flow, DiffusionV) to train.

## Repository layout
| path | contents |
|---|---|
| `code/` | synthetic benchmark, Figure 2 replication, non-Gaussian study |
| `widefield/` | widefield preprocessing, models (`wf_models.py`), experiments (`run_*.py`) and analysis (`analyze_*.py`) |
| `results/`, `widefield/results/` | saved metrics (`.jsonl`, one line per run) and summary tables (`.md`) |
| `figures/`, `widefield/figures/` | plots |

Per-run arrays (`.npz`) are not in the repository because of their number; the run scripts regenerate them. Analysis scripts that compute trial-bootstrap intervals need them.

## Acknowledgment
Code, experiment scripts and documentation were written with the help of Claude Code (Anthropic).
The workflow figure was drafted with BioRender's AI illustrator.
The method we reproduce is from the BrainStateDiff paper; the data are from DANDI 002040.

## Task
Scalar response `y | s,u ~ N(mu(s,u), sigma(s,u)^2)` with closed-form heteroscedastic `mu`, `sigma`
(`code/common.py`, paper Eq. S1–S2). Training data exclude a region of the (s,u) plane; we measure how well each
model recovers the conditional distribution **inside the excluded region** (cross-state sampling) and in the observed region.

| model | what it is |
|---|---|
| `GLM` | paper baseline: 16 raised-cosine tensor basis, softplus link, single homoscedastic variance |
| `Diffusion` | paper model: 4x128 SiLU MLP, x0-prediction, cosine schedule (T=1000), deterministic DDIM (50 steps) |
| `GaussMLP` | extension: same MLP trunk, outputs mean and log-variance directly (Gaussian NLL) |
| `Flow` | extension: same trunk, conditional flow matching (linear path), Euler sampler (50 steps) |
| `DiffusionV` | extension / **fix**: identical to `Diffusion` (trunk, cosine schedule, DDIM-50) but trained with **v-prediction** |
| `DiffusionEps` | extension / fix: identical to `Diffusion` but trained with **eps-prediction** |

All neural models share the same trunk, optimiser (AdamW, bs 128, lr 1e-3 cosine, EMA 0.999) and input features.

**Metrics** (pointwise, 1000 fixed evaluation points per region, 64 samples/point): MAE of predicted mean, MAE of predicted
std, and Gaussian KL(true || fitted). An "oracle floor" (64 samples from the true distribution) gives the finite-sample noise floor.

## Experiments (`code/run_experiments.py`)
| name | what varies | seeds |
|---|---|---|
| `main` | paper setting (band `|s-u|<=0.15`, 5000 pts), all 6 models; plus sampling-steps sweep for Diffusion variants/Flow (1–200 steps, no retraining) | 5 |
| `nogap` | trained on full plane (no gap) → lower bound on the band | 3 |
| `band` | band half-width w ∈ {0.05, 0.15, 0.25, 0.35} | 3 |
| `ntrain` | training-set size ∈ {500, 1000, 2500, 5000, 10000} | 3 |
| `ood` | **failure case**: stimulus u > u_max never seen, u_max ∈ {0.5, 0.7, 0.85} (extrapolation, not interpolation) | 3 |

## Key findings (228 runs; full tables in `results/tables.md`, figures in `figures/`)
Missing-area Gaussian KL, main setting, mean over 5 seeds (oracle floor 0.017):

| model | missing KL | observed KL |
|---|---|---|
| DiffusionEps | 0.164 | 0.088 |
| Flow | 0.177 | 0.054 |
| DiffusionV | 0.198 | 0.050 |
| GaussMLP | 0.344 | 0.116 |
| GLM | 0.572 | 0.121 |
| Diffusion (paper, x0-pred) | 1.591 | 1.277 |

* **The paper-style x0-prediction diffusion model under-disperses.** Its samples have ~58% of the true std (Flow: ~98%), so KL is
  bad even on observed data (1.28) and in the no-gap control (1.91); it also gets *worse* with more sampling steps.
  This is a property of our implementation/setup (x0 target, MSE loss, small MLP), not necessarily of the paper's.
* **Changing only the training target fixes it.** v- and eps-prediction (same net, schedule, sampler) match Flow
  and beat GaussMLP/GLM in the missing area. DiffusionEps / Flow / DiffusionV are within ~1 std of each other.
* Step sweep: Flow and DiffusionV saturate at ~20 steps; DiffusionEps needs >=5 (fails at 1-2 steps); x0-Diffusion degrades with steps.
* Extrapolation (`ood`, u > u_max) is much harder than interpolation for every model.

## Reproduce
```bash
conda activate hw3        # python>=3.10, torch, numpy, pandas, matplotlib (CPU is enough; 2 cores used)
python code/run_experiments.py --workers 2     # ~3 h on 2 CPU cores (228 jobs); resumable (results/results.jsonl)
python code/analyze.py                          # -> figures/*.png, results/tables.md, results/all_results.csv
```

## Deviations from the paper (deliberate)
* **Checkpoint selection.** The paper picks the checkpoint with the lowest KL on half of the *missing* cells (ground truth
  from the region under test). We instead select by **validation CRPS of generated samples on held-out *observed* data**
  — no information from the missing region, and applied identically to all six models.
  We observed that without early stopping the diffusion model memorises the 5000 noisy targets (val loss rises after ~4.5k steps,
  sample variance collapses).
* Training is capped at 12k steps for the neural models (best checkpoints are at 4–9k); GLM uses the paper's 15k.
* Pointwise evaluation instead of 10x10-cell aggregates (the aggregate mixes within-cell variation of mu).
* CPU only; no GPU was available.
* `DiffusionV` / `DiffusionEps` are **not** in the paper; they were added to diagnose and fix the x0-prediction under-dispersion.
  The original `Diffusion` is kept as the paper-faithful baseline and is reported in every table.

## Real-data extension: widefield V1 (DANDI 002040, mouse1) — `widefield/`
Downscaled version of the paper's widefield experiment (CPU only, one mouse, no ViT-MAE/latent stitcher).
Trial = 20 pre-stimulus + 8 response frames of 96x96 ΔF/F, 78 natural images. **State** s = top-4 PCs of pre-stimulus activity;
**stimulus** u = learned embedding of image id; **response** y = top-6 PCs of the late evoked map (4x4-pooled; PCA fit on train file only).
`python widefield/prep.py mouse1; python widefield/run_widefield.py; python widefield/analyze_widefield.py` (data in `/scratch/zab2006/widefield_002040/`).

**Missing pairings:** per image, trials whose state PC1 lies in a per-image quantile range (thresholds from train trials) are never trained on —
`high` (top 25%, extrapolating in state for that image) or `mid` (40–60th pct, interpolation). `none` = nothing held out.
No ground-truth density exists, so generated samples are scored against the real held-out responses (energy score ↓, RMSE, 80% interval coverage).
Checkpoints are chosen by validation energy score on val-file trials outside the missing range. 8 models x 3 splits x 5 seeds = 120 runs.

Missing-region energy score (mean over 5 seeds; seeds vary init only):

| model | high held out | mid held out |
|---|---|---|
| ImgMean (no state) | 1.792 | 1.268 |
| LinGauss | 1.704 | 1.221 |
| GaussMLP (no state) | 1.793 | 1.263 |
| GaussMLP | **1.690** | 1.184 |
| Flow | 1.732 | **1.179** |
| Diffusion (x0, paper-style) | 1.878 | 1.253 |
| DiffusionV | 1.730 | 1.193 |
| DiffusionEps | 1.799 | 1.216 |

* **State matters:** every model that sees the state beats its no-state twin by ~0.08–0.10 ES (paired bootstrap CI excludes 0); no-state models ≈ ImgMean.
* **x0-Diffusion fails again on real data:** it is worst, and badly under-dispersed (80% intervals cover only 45–57% of held-out responses vs ~72–84% for the others).
  v-prediction recovers 0.06–0.15 ES (CI excludes 0), matching Flow (high: Δ=-0.002, CI spans 0).
* **Effects are small and simpler models are competitive.** For `high` (state extrapolation) the plain GaussMLP is best and Flow/DiffusionV are slightly *worse* (+0.04);
  for `mid` (interpolation) Flow is marginally best (−0.006 vs GaussMLP). So we do **not** reproduce a clear advantage of diffusion over simpler generative models here;
  with 6 response PCs that are roughly unimodal Gaussian, a diagonal Gaussian is nearly sufficient.
* Caveats: one mouse; PCA features instead of ViT-MAE latents; per-image state split is our design (the paper's held-out pairings differ);
  seed std reflects initialisation only, the bootstrap CIs are over held-out trials.

## Paper Figure 2 replication (`code/paper_fig2.py`, v2 = Appendix A protocol, literal)
5 seeds; `python code/paper_fig2.py run; python code/paper_fig2.py plot`. Outputs: `figures/fig2_replication_v2*.png` (per-seed layouts, + a version with our DiffusionV),
`results/paper_fig2_v2_table.md`. Follows A.1-A.6: 30k steps (diffusion) / 15k (GLM, constant lr, no EMA), 10x10 grid (72 observed / 28 missing cells),
checkpoint = lowest KL on a fixed half of the missing cells, diffusion evaluated by a **grid sweep** (200 samples at each cell centre), GLM sampled at 200 uniform locations per cell,
plus the paper's "Lower bound" (error of 200 i.i.d. draws from the true distribution).

| model (n=5) | obs mean-err | miss mean-err | obs std-err | miss std-err | miss KL |
|---|---|---|---|---|---|
| Lower bound | 0.026 | 0.024 | 0.016 | 0.013 | - |
| GLM | 0.053 ± 0.002 | 0.133 ± 0.019 | 0.147 ± 0.016 | 0.137 ± 0.021 | 0.158 ± 0.020 |
| Diffusion (x0, paper) | 0.143 ± 0.011 | 0.240 ± 0.028 | 0.149 ± 0.013 | 0.150 ± 0.020 | 1.314 ± 0.371 |
| DiffusionV (ours) | 0.067 ± 0.008 | 0.187 ± 0.050 | 0.037 ± 0.007 | 0.044 ± 0.014 | 0.190 ± 0.084 |

* **We do not reproduce the paper's Fig. 2 claim with our x0-prediction diffusion model.** Under the literal protocol it is *not* better than the GLM on mean error (missing 0.240 vs 0.133)
  and its std error equals the (homoscedastic) GLM's, i.e. it under-disperses. Layout of the figure matches the paper; numbers do not.
* **Correction to our earlier (v1) Fig. 2:** v1 sampled the diffusion model at uniform locations inside each cell, which adds within-cell variation of mu to the estimated std and
  *masks* the collapse (x0 std-err looked like 0.057). At cell centres (the paper's "grid sweep") the collapse is visible (0.149). Evaluation geometry matters for this metric.
* DiffusionV recovers the paper's *std* result (0.037/0.044 vs GLM 0.147/0.137) but not the *mean* result: the GLM remains better on missing-area mean error (0.133 vs 0.187, seed spread is large).
* Our GLM is stronger than the paper's seems to be (missing mean-err 0.133); its checkpoint is chosen very early (~2k steps) by the missing-region KL, which acts as regularisation and leaks missing-region ground truth.
* Remaining ambiguities in the paper text: spacing of the 8 Fourier frequencies (we use geometric 1..27), which run Fig. 2 shows.

### Fig. 2 ablations (`python code/paper_fig2.py ablate --seeds 5`; `results/paper_fig2_ablation_table.md`)
Paper numbers (read off Fig. 2, `results/paper_fig2_values.json`) vs ours; D = mean error, E = std error, 5 seeds:

| | D obs | D miss | E obs | E miss |
|---|---|---|---|---|
| paper BrainStateDiff | 0.047 | 0.104 | 0.052 | 0.063 |
| paper GLM | 0.047 | 0.328 | 0.129 | 0.223 |
| ours Diffusion (x0) | 0.143 | 0.240 | 0.149 | 0.150 |
| ours DiffusionV | 0.067 | 0.187 | 0.037 | 0.044 |
| ours DiffusionEps | 0.111 | 0.176 | 0.069 | 0.072 |
| ours GLM (ckpt = lowest missing-region KL, as in paper) | 0.053 | 0.133 | 0.147 | 0.137 |
| ours GLM, **final** checkpoint (15k steps, no selection) | 0.053 | 0.356 | 0.127 | 0.168 |
| ours GLM, checkpoint by val CRPS on observed data | 0.049 | 0.231 | 0.128 | 0.130 |

x0-diffusion details the paper leaves open do **not** rescue it: DDIM eta=1, linear Fourier-frequency spacing, no x0 clipping (identical to default),
200 DDIM steps, and eta=1+linear all give missing mean-err 0.24-0.28 and missing KL 1.3-2.9, i.e. equal or worse than the default.

### Did we reproduce Fig. 2? Verdict
* **Exact numbers: no. Trend: only partly, and only with a modified diffusion model.**
* **Paper claim:** diffusion beats the GLM in the missing area on both mean error (0.104 vs 0.328, ~3x) and std error (0.063 vs 0.223, ~3.5x), and matches it on observed cells.
* **Paper-faithful x0 diffusion (ours): trend not reproduced.** Missing mean-err 0.240 is *worse* than the GLM (0.133); std-err 0.150 is equal to the GLM's (0.137);
  observed-region errors are 3x the paper's (0.143 vs 0.047). The model under-disperses (see above), and none of the unspecified details we tried fix it.
* **DiffusionV (ours, not in the paper): trend reproduced for std, not for mean.** Missing std-err 0.044 (paper 0.063, GLM 0.137-0.223): the same ~3x advantage over the GLM.
  Missing mean-err 0.187 is better than the paper's GLM (0.328) but worse than our default GLM (0.133) and the paper's diffusion (0.104).
* **DiffusionEps (ours, same protocol, 5 seeds) is the closest to the paper's diffusion numbers:** missing mean-err 0.176 (paper 0.104), missing std-err 0.072 (paper 0.063), missing KL 0.143
  (best of all models). Observed-region errors are still ~2x the paper's (0.111/0.069 vs 0.047/0.052). So changing only the training target (v or eps instead of x0) recovers most of the paper's
  qualitative result; eps-prediction is the best match for the *std* panel and DiffusionV for the observed std. Neither matches the paper's mean error.
* **Why x0 fails: it is the loss weighting, not the network target** (Fig. 2 protocol, 5 seeds, `x0_w_*` / `*_linsched` in `results/paper_fig2_ablation_table.md`). Training the *same x0-output network* with an SNR-weighted MSE
  (`w = SNR`, mathematically the eps loss) recovers the fix, and is the closest match to the paper on the **observed** area:

  | variant | D obs | D miss | E obs | E miss | miss KL |
  |---|---|---|---|---|---|
  | paper BrainStateDiff | 0.047 | 0.104 | 0.052 | 0.063 | - |
  | x0, unweighted (paper loss) | 0.143 | 0.240 | 0.149 | 0.150 | 1.314 |
  | x0, weight SNR (= eps loss) | 0.057 | 0.172 | 0.033 | 0.040 | 0.152 |
  | x0, weight 1+SNR (= v loss) | 0.069 | 0.161 | 0.039 | 0.047 | 0.192 |
  | x0, Min-SNR-5 weight | 0.109 | 0.196 | 0.094 | 0.089 | 0.432 |
  | eps-prediction | 0.111 | 0.176 | 0.069 | 0.072 | 0.143 |
  | v-prediction | 0.067 | 0.187 | 0.037 | 0.044 | 0.190 |

  Our interpretation (the weighting result is measured; this mechanism is not tested directly): the unweighted x0 loss is dominated by high-noise timesteps, where the optimal prediction is the conditional mean, so little gradient signal goes to fine (low-noise) detail and the sampled spread collapses. Up-weighting low-noise steps by SNR fixes it
  (obs mean-err 0.143 -> 0.057, paper 0.047; miss KL 1.31 -> 0.15). Min-SNR-5 caps the weight and only partly helps. This is our best reproduction of the paper's observed-area numbers; the missing-area mean error (0.16-0.17) still exceeds the paper's 0.104.
* **Noise schedule does not change the picture** (linear DDPM betas instead of cosine): x0 still fails (miss KL 2.22, E-miss 0.173) while v- and eps-prediction still work
  (miss KL 0.209 / 0.148; E-miss 0.050 / 0.050). Eps with the linear schedule has the lowest missing mean-err of all our diffusion variants (0.158) and the lowest KL (0.148 vs 0.143 for cosine, same within noise).
* **The discrepancy is largely the GLM baseline.** Our default GLM (checkpoint chosen by missing-region KL, ~2k steps) is much stronger than the paper's (missing D 0.133 vs 0.328).
  With the **final** checkpoint our GLM gets D-miss 0.356 / E-miss 0.168, close to the paper's GLM (0.328 / 0.223). Against that baseline DiffusionV wins on both
  (mean 0.187 vs 0.356, std 0.044 vs 0.168), matching the paper's qualitative ordering. This suggests the paper's GLM was not early-stopped on the missing region,
  but that is an inference: the paper's text is ambiguous, and the final-checkpoint GLM is arguably over-trained.
* Layout and lower-bound row of the figure match the paper; absolute errors differ as above.
* Remaining unknowns: paper values were read off the figure (approximate), Fourier frequency spacing, which runs the paper shows.

## Widefield data-scaling (high-state held out; `widefield_tables.md`)
Missing-region energy score vs fraction of training trials (mean over seeds):

| frac | GaussMLP | Flow | DiffusionV | DiffusionEps | Diffusion (x0) |
|---|---|---|---|---|---|
| 0.1 | 1.804 | 1.785 | 1.782 | 2.183 | 2.375 |
| 0.25 | 1.765 | 1.762 | 1.750 | 2.004 | 2.192 |
| 0.5 | 1.735 | 1.753 | 1.746 | 1.905 | 2.001 |
| 1.0 | 1.690 | 1.732 | 1.730 | 1.799 | 1.878 |

* Everything improves with data. Flow and DiffusionV are slightly best at small data (<=25%), but the gap to GaussMLP is ~0.02 and reverses at full data.
  x0/eps diffusion are much worse when data is scarce. So there is no clear low-data advantage for diffusion over a Gaussian MLP.
* Note: 0.1/0.25/0.5 have 3 seeds; 1.0 has 5.

## Widefield robustness: second mouse and 16 response PCs (5 seeds each; `widefield/results/widefield_tables_{mouse2,dy16,mouse2_dy16}.md`)
Same protocol as above, repeated on `mouse2` and/or with 16 response PCs instead of 6 (`dy16`; energy scores are not comparable across `dy`). Missing-region energy score, lower is better:

| setting | split | ImgMean | GaussMLP | Flow | DiffusionV | DiffusionEps | Diffusion (x0) |
|---|---|---|---|---|---|---|---|
| mouse1, 6 PCs | high | 1.792 | **1.690** | 1.732 | 1.730 | 1.799 | 1.878 |
| mouse1, 16 PCs | high | 2.896 | **2.842** | 2.876 | 2.880 | 2.938 | 3.115 |
| mouse2, 6 PCs | high | 1.636 | **1.544** | 1.551 | 1.553 | 1.671 | 1.780 |
| mouse2, 16 PCs | high | 2.691 | 2.665 | **2.646** | 2.653 | 2.780 | 2.985 |
| mouse1, 16 PCs | mid | 2.234 | 2.181 | **2.158** | 2.201 | 2.243 | 2.254 |
| mouse2, 6 PCs | mid | 1.292 | 1.220 | **1.212** | 1.228 | 1.251 | 1.282 |
| mouse2, 16 PCs | mid | 2.257 | 2.207 | **2.193** | 2.233 | 2.281 | 2.298 |

* The conclusions hold on both mice and both response dimensionalities: state helps (GaussMLP beats its no-state twin, CI excludes 0 in all settings),
  x0-diffusion is worst everywhere (under-dispersed, 80% coverage 0.45-0.61), and v-prediction repairs it (ES -0.05 to -0.33 vs x0, CI excludes 0).
* Flow vs GaussMLP flips sign across settings (Flow better on `mid`, and on `high` with mouse2/16 PCs; GaussMLP better on `high` with mouse1/6 PCs and mouse2/6 PCs),
  with differences of 0.01-0.04 ES. There is no consistent advantage of diffusion/flow over a diagonal Gaussian MLP.
* DiffusionEps is over-dispersed at 16 PCs (std-ratio 1.07-1.39 on missing data) and is worse than DiffusionV there.

## Synthetic data for image decoding (small-scale analogue of paper Table S2; `widefield/synth_classify.py`, `widefield/analyze_synth.py`)
Question: do synthetic V1 responses from a generator help a 78-way image classifier? Generators are fit on real train trials (16 response PCs, all pairings observed), then sample
**matched-state** (y ~ p(.|s_i,u_i)) or **cross-state** (state borrowed from a random trial of a *different* image) data at 1x/10x/40x the real train size. MLP classifier, early stopping on real
val accuracy, test accuracy on real trials; 5 seeds, 2 mice. Full tables: `widefield/results/synth_classify_tables.md`; figure: `figures/fig_synth_classify.png`.

Test accuracy at 10x (mean over 5 seeds; chance 0.013; seed std 0.003-0.016):

| | mouse1 real-only 0.179 | | mouse2 real-only 0.271 | |
|---|---|---|---|---|
| generator | synth-only matched | + real finetune matched | synth-only matched | + real finetune matched |
| ImgMean | 0.167 | 0.181 | 0.271 | 0.281 |
| LinGauss | 0.169 | 0.182 | 0.268 | 0.275 |
| GaussMLP | 0.149 | 0.189 | 0.245 | 0.277 |
| Flow | 0.170 | 0.187 | 0.268 | 0.276 |
| Diffusion (x0) | 0.153 | 0.182 | 0.259 | 0.279 |
| DiffusionV | 0.155 | 0.189 | 0.257 | 0.282 |
| DiffusionEps | 0.168 | 0.184 | 0.266 | 0.284 |

* **We do not reproduce the paper's large gain.** The paper reports synthetic-only accuracy of 0.71-0.79 for BrainStateDiff vs 0.05-0.25 for LFADS/GLM/etc. Here synthetic-only training
  approaches but never clearly exceeds real-only accuracy, and synthetic pretraining + real finetuning adds at most ~+0.01 (within seed noise).
* **The generators are not distinguishable, and the no-state ImgMean baseline is as good as any.** A per-image Gaussian already carries the class-conditional information that a classifier on 16 PCs can use,
  so a better conditional generator has little left to add. Synthetic-only accuracy is *lower* for under-dispersed generators (x0 diffusion, std-ratio 0.67-0.76) and for GaussMLP, and rises with the amount of synthetic data.
* **Cross-state samples are as useful as matched-state samples** (differences <= 0.01, within noise), i.e. no benefit and no harm from unobserved pairings.
* Caveats: PCA features of one-trial responses, not the paper's full spatiotemporal maps and latent stitcher; real-only accuracy is low (0.18-0.27) so the headroom is small; the paper's baselines are generators that
  produce full movies and fail at that task (0.05), which our low-dimensional baselines do not.

## Trial-average fidelity and state use (analogues of paper Tables S1 and S6/S8; `widefield/fidelity.py`, `widefield/state_use.py`, `widefield/analyze_fid_state.py`)
16 response PCs, 2 mice, 5 seeds, generators fit on all real train trials. Full tables: `widefield/results/fidelity_state_tables.md`.

**Fidelity (Table S1 analogue).** Pearson correlation over response PCs between the real test trial-average of an image and the synthetic trial-average (within-key = same image; across-key = other images, ~0 for all).
Matched-state: sampled with the test trials' own states; cross-state: states borrowed from test trials of a different image. "Ceiling" = real train-average vs real test-average (mouse1 0.584, mouse2 0.691).

| generator | mouse1 matched | mouse1 cross | mouse2 matched | mouse2 cross |
|---|---|---|---|---|
| ImgMean (no state) | 0.579 | 0.579 | 0.688 | 0.688 |
| LinGauss | 0.622 | 0.569 | 0.701 | 0.673 |
| GaussMLP | 0.614 | 0.538 | 0.693 | 0.644 |
| Flow | 0.621 | 0.547 | 0.706 | 0.658 |
| Diffusion (x0) | 0.576 | 0.514 | 0.676 | 0.633 |
| DiffusionV | 0.604 | 0.529 | 0.692 | 0.642 |
| DiffusionEps | 0.602 | 0.538 | 0.676 | 0.634 |

* **Matched-state fidelity sits at the noise ceiling for every generator** (0.58-0.62 vs ceiling 0.58; 0.68-0.71 vs 0.69), so this metric cannot separate them: the paper's gap (BrainStateDiff 0.95 vs GLM 0.50) does **not** reproduce; our simple GLM-like `LinGauss` is as good as Flow and better than x0-diffusion. Values slightly above the ceiling are expected, since matched sampling also reuses the test trials' states.
* **Cross-state samples have lower fidelity than matched ones for all state-aware models** (drop 0.03-0.08), as in the paper (0.95 -> 0.77): borrowing a state from another image's trial shifts the image average. The no-state ImgMean is unaffected by construction.

**State use (Table S6/S8 analogue).** Held-out energy score (lower is better) with the true state, a state borrowed from a different image's test trial, or the mean state (zeros). Gain = ES(different) - ES(true).

| model | mouse1 true ES | mouse1 gain | mouse2 true ES | mouse2 gain |
|---|---|---|---|---|
| GaussMLP (no state) | 2.552 | 0 | 2.517 | 0 |
| LinGauss | 2.496 | 0.122 | 2.467 | 0.123 |
| GaussMLP | 2.469 | 0.192 | 2.443 | 0.191 |
| Flow | 2.454 | 0.193 | 2.427 | 0.181 |
| Diffusion (x0) | 2.581 | 0.228 | 2.547 | 0.221 |
| DiffusionV | 2.493 | 0.159 | 2.460 | 0.160 |
| DiffusionEps | 2.535 | 0.210 | 2.520 | 0.199 |

* **All state-aware models use the trial-specific state** (replacing it with another trial's state hurts by 0.12-0.23 ES, CI over seeds excludes 0; the mean state hurts by 0.03-0.10), consistent with the paper's claim that state matters.
* **Diffusion does not rely on the state more than the simpler neural models.** Flow and GaussMLP have gains of ~0.19, DiffusionV 0.16; only x0 / eps diffusion show larger gains (0.21-0.23), and this is **confounded**: these are the models with the worst true-state ES
  and the most mis-calibrated spread, and a wrong-state shift is penalised more by a sharper (under-dispersed) predictive distribution. We therefore do not read it as better state use.
* The paper's comparison (larger gain for BrainStateDiff than for LFADS) is against a different baseline family; our result is only that no diffusion variant uses the state *better* than a Gaussian MLP or flow here.

## Training length: learning curves of the Fig. 2 protocol (`code/analyze_training_length.py`, `figures/fig2_training_length.png`, `results/fig2_training_length.md`)
From the saved histories (5 seeds, checkpoint every 500 steps up to 30k). Metric: the paper's checkpoint criterion, Gaussian KL on a fixed half of the missing cells (uses missing-region ground truth, so this shows what an oracle early-stopper sees).

| model | best step (mean) | KL at best step | KL at last checkpoint (30k, 15k for GLM) | last / best |
|---|---|---|---|---|
| x0 (paper loss) | 6600 | 1.139 | 96.7 | 91x |
| x0, SNR-weighted | 24000 | 0.139 | 0.153 | 1.1x |
| eps | 6400 | 0.150 | 0.666 | 6x |
| v | 4600 | 0.172 | 2.817 | 25x |
| GLM | 1900 | 0.157 | 0.521 | 3x |

* **Early stopping matters hugely for every model except SNR-weighted x0.** v-, eps- and (especially) unweighted x0-prediction models are best after 4-7k steps and degrade as they memorise the 5000 noisy targets (spread collapses, KL grows 6-90x by 30k steps).
  The paper's protocol trains 30k steps; with the paper's own x0 loss that only works with the checkpoint selection that we replicate here.
* **SNR-weighted x0 is the only variant whose missing-region KL is stable over training** (best at ~24k steps, KL only 10% worse at 30k) while reaching the best KL of all models (0.139). It does not need oracle early stopping.
  Speculation, not tested: a model trained for the paper's full 30k steps would behave sensibly only with such a weighting (or with checkpoint selection), so the paper's implementation may differ from the plain unweighted x0-MSE of its Eq. 6.

## 10-seed confirmation and capacity sweep (`code/analyze_seeds_capacity.py`, `results/fig2_seeds10_capacity.md`)
**10 seeds** of the Fig. 2 protocol (mean ± s.e.m.; paper in the first rows). All conclusions from the 5-seed tables hold:

| model | D obs | D miss | E obs | E miss | miss KL |
|---|---|---|---|---|---|
| paper BrainStateDiff | 0.047 | 0.104 | 0.052 | 0.063 | - |
| paper GLM | 0.047 | 0.328 | 0.129 | 0.223 | - |
| x0 (paper loss) | 0.148 ± 0.006 | 0.249 ± 0.011 | 0.149 ± 0.004 | 0.147 ± 0.005 | 1.381 ± 0.095 |
| x0, SNR-weighted | 0.059 ± 0.002 | 0.176 ± 0.012 | 0.034 ± 0.001 | 0.037 ± 0.002 | 0.158 ± 0.018 |
| eps | 0.116 ± 0.004 | 0.184 ± 0.013 | 0.064 ± 0.004 | 0.072 ± 0.007 | 0.161 ± 0.016 |
| v | 0.074 ± 0.004 | 0.186 ± 0.014 | 0.038 ± 0.002 | 0.041 ± 0.004 | 0.195 ± 0.026 |
| GLM (ckpt by missing KL) | 0.052 ± 0.001 | 0.142 ± 0.009 | 0.147 ± 0.005 | 0.133 ± 0.007 | 0.169 ± 0.011 |
| GLM (final ckpt) | 0.052 ± 0.001 | 0.359 ± 0.022 | 0.127 ± 0.001 | 0.158 ± 0.007 | 0.527 ± 0.057 |

* Paired over seeds (missing region): SNR-weighted x0 beats paper-loss x0 by -0.072 mean-err, -0.111 std-err, -1.22 KL (all > 10 s.e.m.). It is statistically indistinguishable from eps on mean-err and KL, and better on std-err (-0.036 ± 0.007); vs v the KL gain is small (-0.037 ± 0.014).
* **Against the GLM** the picture depends on the GLM's checkpointing: with the final checkpoint the SNR-weighted diffusion model wins on all three (mean -0.18 ± 0.03, std -0.12 ± 0.01, KL -0.37 ± 0.06), as in the paper.
  With the (missing-region-informed) early-stopped GLM it wins on std-err (-0.096 ± 0.007), ties on KL (-0.011 ± 0.016) and *loses* on mean-err (+0.035 ± 0.011). Observed-area mean-err 0.059 vs paper 0.047; missing 0.176 vs 0.104 are not reproduced exactly.

**Capacity** (trunk width 32/64/128/256 = 6k-0.25M params, 3 seeds; `cap_*` rows in the ablation table):
* **No width rescues the paper-loss x0 model** (missing mean-err 0.23-0.25, KL 1.2-1.4 at every width): the failure is not a capacity problem.
* **SNR-weighted x0 works even with the smallest network** (width 32, 6.4k parameters: missing KL 0.124, obs mean-err 0.059); larger widths are not better (missing KL 0.124 / 0.129 / 0.151 / 0.166 for 32/64/128/256, differences within seed spread of ~0.03-0.04). v-prediction behaves the same way (best at width 32, KL 0.153).
* So on this 2-D problem with 5000 noisy points a small network is enough and bigger networks mainly overfit the noisy targets faster (cf. training-length section).

## Sampling-steps sweep incl. SNR-weighted x0 (main synthetic setting, 12k training steps, 5 seeds; `code/analyze_steps_snr.py`, `figures/fig_steps_snr.png`, `results/steps_snr_table.md`)
Missing-area Gaussian KL vs number of sampling steps (no retraining; DDIM for diffusion, Euler for Flow):

| steps | x0 (paper loss) | x0, SNR-weighted | eps | v | Flow |
|---|---|---|---|---|---|
| 3 | 9.27 | 12.4 | 5.67 | 4.80 | 0.895 |
| 5 | 2.33 | 1.15 | 1.51 | 0.713 | 0.404 |
| 10 | 1.20 | 0.586 | 0.468 | 0.298 | 0.234 |
| 20 | 1.19 | 0.494 | 0.223 | 0.220 | 0.194 |
| 50 | 1.59 | 0.444 | 0.164 | 0.198 | 0.177 |
| 200 | 2.43 | 0.432 | 0.149 | 0.190 | 0.172 |

* **Cost reduction:** Flow and v-prediction reach near-final quality with 10-20 steps (v: 0.22 at 20 steps vs 0.19 at 200; Flow 0.19 vs 0.17), i.e. 5-10x cheaper than the paper's DDIM-50; eps needs ~20-50; nobody is usable at 1-3 steps (KL > 1 even for Flow at 2 steps).
* **x0 (paper loss) gets *worse* with more steps** (1.19 at 20 -> 2.43 at 200): extra denoising iterations amplify its under-dispersion.
* **SNR-weighted x0 improves monotonically and saturates (~0.43 at 100-200 steps), but under the 12k-step cap used in this benchmark it is clearly worse than eps/v/Flow (0.44 vs 0.16-0.20 at 50 steps).** This contradicts the Fig.-2 protocol, where SNR-weighted x0 matched eps/v (KL ~0.16).
  Likely reason (consistent with the training-length section: its best checkpoint there is at ~24k steps): in this benchmark its best checkpoint is at the end of training (step 11500-12000 in all 5 seeds), i.e. it is under-trained, whereas eps/v peak at 4-7k.
  So **the SNR-weighted x0 fix needs a longer training budget than eps/v** (but is stable once trained), and its advantage in Fig. 2 should be read with that in mind. Not tested here: 30k-step training in this benchmark.

## High-dimensional spatiotemporal widefield (128 response PCs) — closer to the paper's scale

Setup (`widefield/prep_st.py`, tag `_st128`): response = frames 20–27 minus pre-stimulus baseline, 4×4-pooled → 8×576 = 4608 values/trial → top-128 PCs (99.9% variance, fit on train, raw scale); state = 16 whitened PCs of the pre-stimulus frame; trunk width 512; 3 seeds, both mice, `high` and `mid` held-out pairings. Tables: `widefield/results/widefield_tables{,_mouse2}_st128.md`, fidelity/state use `fidelity_state_tables_st128.md`, decoding `synth_classify_tables_st128.md`.
**Caveats:** this is *not* the paper's pipeline (no pretrained Stitch-VAE / ViT-MAE latents, coarse pooling), only 3 seeds, and in raw-scaled PCs the low-variance components (std down to ≈0.004) are tiny relative to unit-variance diffusion noise.

Findings (all numbers in the linked tables; ES = energy score, lower is better):
- **No diffusion advantage at full dimensionality either.** Flow has the best missing-pairing ES on both mice; DiffusionV ≈ GaussMLP; paper-loss x0 diffusion collapses (cov80 ≈ 0.05, std-ratio ≈ 0.02) and is the worst model; DiffusionEps is over-dispersed (std-ratio up to 1.3 on `mid`); SNR-weighted x0 is under-dispersed here (cov80 ≈ 0.22–0.29) and 0.01–0.06 ES worse than GaussMLP/Flow.
- **Fidelity (S1 analogue):** cross-state samples score lower than matched-state ones for every learned generator, and no diffusion variant scores above Flow/LinGauss (mouse1 matched-within: Flow 0.528, LinGauss 0.527, x0 0.497, V 0.422, Eps 0.423; real-vs-real reference 0.422). Note that several generators score above the real-vs-real reference, so that number is not a strict ceiling for this metric (`fidelity_state_tables_st128.md`).
- **State use (S6/S8 analogue):** all state-aware models use the state (ES gain 0.10–0.20 for true vs different state) except DiffusionV, which uses it far less (gain ≈ 0.04; we did not investigate why). Paper-loss x0 / Eps gains are confounded by mis-calibration.
- **Decoding (S2 analogue):** real-only classifier 0.76 (mouse1) / 0.84 (mouse2). Synthetic-only training reaches real-only accuracy for ImgMean/LinGauss (class-conditional Gaussians keep the discriminative image mean) but *loses a lot* for learned generators (GaussMLP 0.56, DiffusionV 0.32, Flow 0.26, x0/Eps ≈ 0.17 at ×40). Fine-tuning on real data erases the differences. The paper's claim that diffusion samples are a better training set is **not reproduced**; with our small data and 128-d responses the learned generators lose class information that a per-image mean keeps.

### Ablation: does per-PC whitening of the response rescue diffusion? (`_st128w`, high pairings, 3 seeds)
Hypothesis: unit-variance diffusion noise swamps low-variance PCs in raw scaling. We rescaled every response PC to unit variance (`widefield_tables{,_mouse2}_st128w.md`). ES values are **not comparable** to the raw-scale tables (the metric changes); compare models within a scaling.
- Calibration improves for paper-loss x0 (cov80 0.05 → 0.32, std-ratio 0.02 → 0.29) and SNR-x0 becomes well calibrated (std-ratio 0.96 / 1.06, cov80 0.79 / 0.81); V ≈ Flow ≈ GaussMLP; Eps is strongly over-dispersed (std-ratio 2.0–2.2).
- But accuracy does not improve: ImgMean/LinGauss are as good as or better than every learned model (e.g. mouse1 ES: LinGauss 8.375, Flow 8.416, V 8.422, SNR-x0 8.651, x0 10.107, Eps 10.654). With unit-variance noise PCs most of the whitened response is unpredictable noise, so there is little left for state/stimulus models to gain.
- So response scaling explains part of the *calibration* failure, loss weighting the rest, and neither produces the paper's diffusion advantage on our data.

## Leak-free checkpoint selection (synthetic benchmark, 5 seeds)
The paper's protocol picks the checkpoint with the lowest Gaussian KL on half of the *missing* cells, i.e. it uses ground truth from the region being evaluated. We reran every model with selection by validation CRPS on **observed** data only (`vc_*` and `glm_valcrps` variants in `code/paper_fig2.py`; table `results/fig2_leakfree_selection.md`).

| model | selection | best step | D miss | E miss | KL miss |
|---|---|---|---|---|---|
| x0 (paper loss) | GT-KL (paper) | 6600 | 0.240 ± 0.028 | 0.150 ± 0.020 | 1.314 ± 0.371 |
| x0 (paper loss) | val-CRPS | 5700 | 0.241 ± 0.021 | 0.160 ± 0.012 | 1.450 ± 0.268 |
| x0 SNR-weighted | GT-KL (paper) | 24000 | 0.172 ± 0.036 | 0.040 ± 0.005 | 0.152 ± 0.057 |
| x0 SNR-weighted | val-CRPS | 23200 | 0.176 ± 0.034 | 0.042 ± 0.007 | 0.161 ± 0.061 |
| v-pred | GT-KL (paper) | 4600 | 0.187 ± 0.050 | 0.044 ± 0.014 | 0.190 ± 0.084 |
| v-pred | val-CRPS | 4400 | 0.188 ± 0.035 | 0.042 ± 0.011 | 0.194 ± 0.075 |
| eps-pred | GT-KL (paper) | 6400 | 0.176 ± 0.045 | 0.072 ± 0.025 | 0.143 ± 0.049 |
| eps-pred | val-CRPS | 6000 | 0.183 ± 0.038 | 0.070 ± 0.011 | 0.151 ± 0.046 |
| GLM | GT-KL (paper) | 1900 | 0.133 ± 0.019 | 0.137 ± 0.021 | 0.158 ± 0.020 |
| GLM | val-CRPS | 5500 | 0.231 ± 0.094 | 0.130 ± 0.020 | 0.266 ± 0.137 |

- All diffusion variants are essentially unaffected by the leak (differences ≤ 0.01 in D/E, within one std): their validation-CRPS curves pick nearly the same step as the ground-truth criterion. The SNR-x0 / v / eps conclusions do not depend on it.
- The **GLM is the model that benefits from the leak**: honest selection raises its missing-region mean error from 0.133 to 0.231 (KL .158 → .266, much higher variance). Against the leak-free GLM the diffusion variants (SNR-x0, v, eps) are better on missing-region mean error (≈0.18 vs 0.23) and KL (≈0.15–0.19 vs 0.27), whereas against the paper-style GLM selection the GLM is better on mean error. So the paper's qualitative claim (diffusion beats GLM in the missing region) holds for SNR-x0/v/eps once the GLM's checkpoint is chosen without ground truth; the final-checkpoint GLM (KL .46) is the other extreme. Differences between leak-free GLM and diffusion are within about 1–2 std on D, so we treat this as suggestive, not conclusive.

## Widefield with 30k-step training (16 PCs, 5 seeds, both mice)
Question: is the widefield ordering an artefact of the 12k-step cap (SNR-weighted x0 needed ≈24k steps on the synthetic task)? We reran GaussMLP, Flow, DiffusionV, DiffusionEps and DiffusionSNR at 30k steps, high and mid pairings (`widefield/results/widefield_tables{,_mouse2}_dy16_30k.md`; the 12k tables are the `_dy16` ones; DiffusionSNR was not run at 12k on this data).
Missing-pairing energy score, `high` / `mid`, mean ± std over 5 seeds (lower is better):

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 2.842 ± .007 | 2.184 ± .007 | 2.663 ± .013 | 2.207 ± .008 |
| Flow | 2.874 ± .007 | 2.158 ± .003 | 2.644 ± .009 | 2.192 ± .001 |
| DiffusionV | 2.880 ± .004 | 2.201 ± .010 | 2.653 ± .004 | 2.233 ± .009 |
| DiffusionEps | 2.992 ± .026 | 2.229 ± .004 | 2.818 ± .030 | 2.260 ± .006 |
| DiffusionSNR | 3.039 ± .027 | 2.329 ± .011 | 2.799 ± .028 | 2.397 ± .023 |

- The 12k and 30k results for GaussMLP/Flow/V are essentially identical (≤0.003 ES apart; they were already converged), and Eps changes by ≤0.05 (slightly worse in the `high` condition, mouse1 2.938 → 2.992; the 12k mouse2 values are 2.780 → 2.818).
- SNR-weighted x0 does **not** catch up on this data even with 30k steps: it is 0.15–0.2 ES worse than GaussMLP/Flow/V in every condition (vs DiffusionEps it is worse in 3 of 4 conditions and slightly better on mouse2 `high`, 2.799 vs 2.818), with under-dispersion in `high` (std-ratio .70 mouse1) and over-dispersion in `mid` (1.19). The synthetic-benchmark fix for x0 diffusion therefore does not transfer to the widefield responses.
- Ordering: Flow ≈ GaussMLP < V < {Eps, SNR-x0} (Flow/GaussMLP order varies by condition; Eps vs SNR-x0 is mixed). Training length is not what limits diffusion here.

## Full-covariance Gaussian baseline (`LowRankGauss`)
Does a correlated-Gaussian generator match the generative models? `LowRankGauss` (`widefield/wf_models.py`) has an MLP mean and a state- and image-dependent covariance `diag(exp(lv)) + F Fᵀ` (rank 16), trained with the exact Gaussian likelihood (Woodbury / determinant lemma); checkpoint chosen by observed-data validation energy score (no leak). Compared with `LinGauss` (linear mean, one fixed full covariance), it tests state-dependent correlations. Tables: the `widefield_tables*_dy16.md` (5 seeds) and `*_st128.md` (3 seeds) files. Missing-pairing ES (lower is better), `high` / `mid`:

| data | model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|---|
| 16 PC | GaussMLP | 2.842 | 2.181 | 2.665 | 2.207 |
| 16 PC | Flow | 2.876 | 2.158 | 2.646 | 2.193 |
| 16 PC | DiffusionV | 2.880 | 2.201 | 2.653 | 2.233 |
| 16 PC | **LowRankGauss** | 2.874 | 2.193 | 2.681 | 2.220 |
| 128 PC | GaussMLP | 0.910 | 0.549 | 0.787 | 0.559 |
| 128 PC | Flow | 0.862 | 0.579 | 0.755 | 0.580 |
| 128 PC | DiffusionV | 0.914 | 0.590 | 0.822 | 0.608 |
| 128 PC | **LowRankGauss** | 0.889 | 0.546 | 0.820 | 0.558 |

- At 16 PCs the low-rank covariance does **not** help: it is 0.012–0.032 ES worse than GaussMLP (paired-bootstrap CIs exclude 0) and about level with Flow/V (mixed signs, some CIs overlapping 0). Its 80% intervals are slightly under-covering (cov80 .68–.75 on missing pairings).
- At 128 PCs it is the best or tied-best non-Flow model: better than GaussMLP on mouse1 `high` (−0.021, CI excludes 0), tied on the other three conditions or worse on mouse2 `high` (+0.033); better than DiffusionV in 3 of 4 conditions (tied on mouse2 `high`); better than Flow on `mid` (−0.033, −0.022) but worse than Flow on `high` (+0.027, +0.066).
- Conclusion: a simple correlated Gaussian is competitive with the generative models we trained: at 16 PCs it is within ≈0.03 ES of DiffusionV in all four conditions (better in 2, worse on mouse2 `high` by 0.028, tied on mouse1 `high`), and at 128 PCs it beats DiffusionV in 3 of 4 conditions and the other diffusion variants (x0, Eps, SNR-x0) in all. Flow is still the best model on `high` pairings. There is no case in this reduced setting where a diffusion model clearly beats the Gaussian/flow baselines.

## Post-hoc calibration test (16 PCs, 5 seeds, both mice)
Question: is the diffusion models' deficit just mis-calibrated spread? `widefield/calibrate.py` retrains each model exactly as in the main widefield runs (12k steps), then fits **one global temperature c** on validation trials outside the held-out range (the data already used for checkpoint selection, so no leak) by minimising validation energy score of `x' = mean_K(x) + c (x − mean_K(x))`, and scores the held-out (missing) and observed trials at c = 1 and c = c*. Full tables: `widefield/results/calibrate_tables_dy16.md` (aggregator `analyze_calibrate.py`). Missing-pairing ES, raw → calibrated (c*), mean of 5 seeds:

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 2.842 → 2.838 (1.03) | 2.181 → 2.181 (1.05) | 2.665 → 2.660 (1.05) | 2.207 → 2.208 (1.05) |
| Flow | 2.876 → 2.859 (1.08) | 2.158 → 2.160 (1.05) | 2.646 → 2.630 (1.10) | 2.193 → 2.195 (1.05) |
| x0 (paper loss) | 3.115 → 2.990 (1.49) | 2.254 → 2.204 (1.43) | 2.985 → 2.873 (1.53) | 2.298 → 2.244 (1.49) |
| DiffusionV | 2.880 → 2.880 (1.00) | 2.201 → 2.201 (1.00) | 2.653 → 2.647 (1.05) | 2.233 → 2.233 (1.00) |
| DiffusionEps | 2.938 → 2.950 (0.83) | 2.243 → 2.212 (0.80) | 2.780 → 2.768 (0.85) | 2.281 → 2.254 (0.84) |
| DiffusionSNR | 3.024 → 3.031 (0.96) | 2.354 → 2.362 (1.05) | 2.865 → 2.864 (0.99) | 2.457 → 2.456 (1.01) |
| LowRankGauss | 2.874 → 2.847 (1.14) | 2.193 → 2.190 (1.15) | 2.681 → 2.658 (1.15) | 2.220 → 2.214 (1.19) |

- **Calibration is a real but partial explanation for the paper-loss x0 model**: it needs c* ≈ 1.4–1.5 (its spread is ≈ 30–35% too small) and gains 0.05–0.125 ES, the largest effect of any model, yet it stays worse than GaussMLP and Flow in all conditions and worse than V in three of four (tied with V on mouse1 mid, 2.204 vs 2.201; e.g. 2.990 vs 2.838 for GaussMLP on mouse1 high).
- **DiffusionEps** is over-dispersed (c* ≈ 0.8–0.85); shrinking helps by 0.012–0.032 ES on 3 of 4 conditions and slightly hurts on mouse1 high (+0.012), so it also does not reach V/Flow/GaussMLP.
- **DiffusionV, DiffusionSNR, GaussMLP and Flow are already near-calibrated** (c* ≈ 1.0–1.1; gains ≤ 0.017 ES, or none). SNR-x0's gap to the other models is therefore **not** a spread problem; it comes from its sample mean/accuracy, which this one-parameter correction cannot change.
- **The model ranking does not change** after calibration. Rescaling samples around their own sample mean cannot fix a biased mean, and it is a single scalar fit on observed-range validation trials, which may not hold in the held-out state range. Coverage after calibration remains below nominal 0.80 for most models on `high` pairings (state extrapolation), which is a separate issue from global scale.

### Calibration test at 128 PCs (3 seeds; `widefield/results/calibrate_tables_st128.md`)
Same protocol, width 512. Missing-pairing ES raw → calibrated (c*):

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 0.910 → 0.899 (1.17) | 0.549 → 0.550 (1.07) | 0.787 → 0.781 (1.10) | 0.559 → 0.558 (1.10) |
| Flow | 0.862 → 0.867 (0.88) | 0.579 → 0.567 (0.88) | 0.755 → 0.758 (0.88) | 0.580 → 0.568 (0.85) |
| x0 (paper loss)† | 1.101 → 0.943 | 0.695 → 0.579 | 1.000 → 0.837 | 0.722 → 0.590 |
| DiffusionV | 0.914 → 0.921 (0.85) | 0.590 → 0.575 (0.85) | 0.822 → 0.828 (0.85) | 0.608 → 0.596 (0.85) |
| DiffusionEps | 0.952 → 0.944 (0.55) | 0.886 → 0.695 (0.52) | 0.914 → 0.852 (0.55) | 0.892 → 0.719 (0.53) |
| DiffusionSNR | 0.923 → 0.923 (1.00) | 0.585 → 0.581 (0.95) | 0.819 → 0.822 (0.97) | 0.614 → 0.609 (0.92) |
| LowRankGauss | 0.889 → 0.870 (1.30) | 0.546 → 0.548 (1.25) | 0.820 → 0.803 (1.23) | 0.558 → 0.557 (1.22) |

† The x0 row uses the global temperature from the wide grid (0.25–64, `calibrate_pc.py`); the fitted c* is 6.3–8. The first run of this test (`calibrate.py`, grid 0.3–3.0) truncated it (0.998 / 0.609 / 0.914 / 0.635). The other rows are from `calibrate.py`.
- DiffusionEps and x0 gain the most (up to 0.19 ES and 0.16 ES). Eps's c* ≈ 0.52–0.55 means its spread is about twice too large; x0's spread is far too small.
- Flow and DiffusionV are slightly over-dispersed (c* ≈ 0.85–0.88) and gain ≤ 0.015 ES in the cases where shrinking helps (it makes `high` slightly worse, ≤ +0.007), GaussMLP and LowRankGauss are slightly under-dispersed (c* 1.07–1.30; gains ≤ 0.018). SNR-x0 is left at c* ≈ 1 with cov80 still ≈ 0.22–0.28.
- **Calibration changes the ranking only for x0 on `mid`**: it moves from worst-but-one to level with Flow and DiffusionV. LowRankGauss/GaussMLP stay best on `mid`, and Flow and the Gaussians stay ahead of x0 on `high`.
- Calibrated x0 still has unrealistic spread (cov80 ≈ 0.08–0.14 on the block-calibrated run), so the lower ES does not mean its distribution is right.

## Per-PC-block calibration (`widefield/calibrate_pc.py`, `widefield/analyze_calibrate_pc.py`)
Follow-up to the global-temperature test: same protocol (12k steps, temperature fit on validation trials outside the held-out range, applied as `x' = mean_K(x) + c (x − mean_K(x))`), but the temperature is fit separately for **8 blocks of consecutive response PCs** (ordered by variance; coordinate descent over a 0.25–64 geometric grid), so a model can be over-dispersed on leading PCs and under-dispersed on trailing ones. Tables: `widefield/results/calibrate_pc_tables_{dy16,st128}.md`.

### 16 PCs (5 seeds, both mice) — missing-pairing ES, raw / global c / per-block c
| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 2.842 / 2.842 / 2.834 | 2.181 / 2.181 / 2.183 | 2.665 / 2.665 / 2.658 | 2.207 / 2.207 / 2.211 |
| Flow | 2.876 / 2.876 / 2.853 | 2.158 / 2.158 / 2.165 | 2.646 / 2.638 / 2.628 | 2.193 / 2.193 / 2.201 |
| x0 (paper loss) | 3.115 / 2.983 / 2.987 | 2.254 / 2.211 / 2.206 | 2.985 / 2.871 / 2.871 | 2.298 / 2.249 / 2.245 |
| DiffusionV | 2.880 / 2.880 / 2.876 | 2.201 / 2.201 / 2.207 | 2.653 / 2.653 / 2.647 | 2.233 / 2.233 / 2.235 |
| DiffusionEps | 2.938 / 2.958 / 2.945 | 2.243 / 2.212 / 2.214 | 2.780 / 2.773 / 2.768 | 2.281 / 2.252 / 2.256 |
| DiffusionSNR | 3.024 / 3.024 / 3.024 | 2.354 / 2.354 / 2.366 | 2.865 / 2.865 / 2.861 | 2.457 / 2.457 / 2.461 |
| LowRankGauss | 2.874 / 2.837 / 2.845 | 2.193 / 2.200 / 2.191 | 2.681 / 2.655 / 2.656 | 2.220 / 2.220 / 2.217 |

- **Per-block temperatures add almost nothing over one global temperature** at 16 PCs: differences are ≤ 0.02 ES and of mixed sign (block fits are slightly worse in several `mid` cells, i.e. mild overfitting of 8 parameters to 600 validation trials). The paper-loss x0 model's gain comes from a uniform scale (median block c ≈ 1.6), not from a PC-specific one.
- Block-calibrated coverage and std-ratio move toward nominal for x0 (cov80 0.55–0.63 → 0.72–0.80), but ES stays worse than GaussMLP/Flow/V, so the earlier conclusion holds: **calibration does not change the model ranking**.
- (Global-temperature numbers here come from `calibrate_pc.py` retrains and differ from the table above by seed-level noise, ≤ 0.02 ES.)

### 128 PCs (3 seeds, width 512) — missing-pairing ES, raw / global c / per-block c
Here the temperature grid is 0.25–64 (the earlier `calibrate.py` grid stopped at 3.0, which truncated the paper-loss x0 model).

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 0.910 / 0.896 / 0.896 | 0.549 / 0.551 / 0.551 | 0.787 / 0.780 / 0.776 | 0.559 / 0.560 / 0.559 |
| Flow | 0.862 / 0.862 / 0.866 | 0.579 / 0.579 / 0.571 | 0.755 / 0.757 / 0.757 | 0.580 / 0.570 / 0.572 |
| x0 (paper loss) | 1.101 / 0.943 / 0.943 | 0.695 / 0.579 / 0.579 | 1.000 / 0.837 / 0.837 | 0.722 / 0.590 / 0.589 |
| DiffusionV | 0.914 / 0.925 / 0.919 | 0.590 / 0.590 / 0.581 | 0.822 / 0.832 / 0.826 | 0.608 / 0.594 / 0.596 |
| DiffusionEps | 0.952 / 0.936 / 0.943 | 0.886 / 0.702 / 0.698 | 0.914 / 0.850 / 0.852 | 0.892 / 0.728 / 0.720 |
| DiffusionSNR | 0.923 / 0.923 / 0.921 | 0.585 / 0.585 / 0.585 | 0.819 / 0.819 / 0.818 | 0.614 / 0.614 / 0.613 |
| LowRankGauss | 0.889 / 0.872 / 0.870 | 0.546 / 0.548 / 0.548 | 0.820 / 0.803 / 0.802 | 0.558 / 0.558 / 0.557 |

- With the grid extended past 3.0, the paper-loss x0 model's global c* is 6.3–8 (per-block median 1.1–2.3; individual blocks up to ≈ 20) and it gains 0.12–0.16 ES, more than the truncated `calibrate.py` fit (0.09–0.10). Calibrated x0 (0.579 / 0.589 on `mid`) is then **level with Flow** and slightly better than DiffusionV/SNR-x0 on `mid`, but still worse than GaussMLP/LowRankGauss (≈ 0.55) and on `high` (0.943 / 0.837 vs. 0.87–0.90 / 0.78–0.80 for the Gaussians). So the x0 model's deficit at 128 PCs is mostly (not entirely) a spread problem: the 0.3–3.0 grid overstated the remaining gap.
- x0's sample spread is still unrealistic after calibration: cov80 only 0.08–0.14 on `high`/`mid` and std-ratio 0.10–0.20, i.e. rescaling fixes the energy score through its sample mean term, not the distributional shape. DiffusionSNR is likewise stuck at cov80 ≈ 0.2–0.3.
- DiffusionEps is over-dispersed (median c ≈ 0.25–0.63); calibration cuts ES by up to 0.19 on `mid` but leaves it ≈ 0.15 ES behind the best models.
- Per-block temperatures again give ≤ 0.01 ES over a global one (mixed sign), and lower the coverage of GaussMLP/Flow/V (cov80 0.84–0.92 → 0.40–0.85, e.g. GaussMLP m2 high 0.83 → 0.40) by shrinking trailing-PC blocks to the grid floor 0.25. The blocks are fit on ES, which is insensitive to low-variance PCs, so block temperatures there are weakly identified. **Prefer the single global temperature.**
- Ranking after calibration: LowRankGauss ≈ GaussMLP < Flow ≈ calibrated x0 (on `mid`) ≲ V ≈ SNR-x0 < Eps; on `high`, Flow/Gaussians lead and x0 trails by 0.05–0.08 ES.

## Non-Gaussian responses: when does a richer distribution matter? (`code/exp_nongauss.py`, `code/mdn.py`, 5 seeds)
The paper's benchmark is Gaussian, so a Gaussian head is correctly specified. We replaced it with a two-component mixture whose mode separation `sep` is varied (0 = unimodal), keeping the same missing band, 5000 training points, 12k steps (GLM 15k) and checkpoint selection by validation CRPS on observed data. `MDN` is a 5-component mixture density network with the same trunk: the control for "any multimodal model" versus "diffusion/flow". Full tables: `results/nongauss_tables.md`; figure: `figures/fig_nongauss.png` (`python code/analyze_nongauss.py`).

Missing-region W1 (lower is better):

| model | sep=0 | 0.25 | 0.5 | 0.75 | 1.0 |
|---|---|---|---|---|---|
| GLM | .198 | .259 | .393 | .533 | .648 |
| GaussMLP | .149 | .201 | .288 | .397 | .527 |
| MDN | .169 | .185 | .220 | .238 | **.266** |
| Flow | **.100** | .158 | .256 | .319 | .361 |
| Diffusion (x0) | .164 | .215 | .332 | .470 | .603 |
| DiffusionV | .109 | .157 | .187 | .250 | .323 |
| DiffusionEps | .102 | **.144** | **.186** | .247 | .316 |

- As the response becomes bimodal, MDN, Flow, V and Eps pull clearly ahead of the single-Gaussian models.
- **This is not specific to diffusion.** At `sep=1` the MDN beats Flow, V and Eps on the missing region (paired over seeds, MDN lower in all 5 for each). At `sep=0.5` V and Eps are better than the MDN; at `sep=0` Flow/V/Eps are best.
- In the observed region the MDN is best for `sep` ≥ 0.25.
- Paper-style x0 diffusion stays poor at every separation.

## Standardising each response PC inside the model, 128 PCs (`widefield/run_std.py`, 3 seeds, both mice)
At 128 PCs the responses were fed to the models on their raw scale (median PC std ≈ 0.012, leading PC ≈ 1), against unit-variance diffusion/flow noise. Here each neural model is trained on per-PC standardised responses (statistics from training trials) and samples are rescaled **before** checkpoint selection, calibration and scoring, so ES is comparable with the unstandardised tables (unlike the `_st128w` ablation). Applied to all models, baselines included.

Missing-pairing ES, raw samples, unstandardised → standardised:

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 0.910→0.866 | 0.549→0.546 | 0.787→0.761 | 0.559→0.563 |
| LowRankGauss | 0.889→0.898 | 0.546→0.554 | 0.820→0.784 | 0.558→0.576 |
| Flow | 0.862→0.869 | 0.579→0.556 | 0.755→0.760 | 0.580→0.564 |
| Diffusion (x0) | 1.101→1.024 | 0.695→0.634 | 1.000→0.909 | 0.722→0.657 |
| DiffusionV | 0.914→0.883 | 0.590→0.565 | 0.822→0.765 | 0.608→0.578 |
| DiffusionEps | 0.952→1.139 | 0.886→1.148 | 0.914→1.375 | 0.892→1.221 |
| DiffusionSNR | 0.923→0.944 | 0.585→0.586 | 0.819→0.887 | 0.614→0.632 |

- DiffusionV and x0 improve in all four conditions. V's gap to the best model shrinks from 0.044–0.067 to 0.005–0.019 ES; it is still not first anywhere.
- Coverage of x0 and SNR-x0 improves a lot (cov80 0.03–0.05 → 0.33–0.40 and 0.22–0.29 → 0.77–0.84), while GaussMLP/LowRankGauss/Flow/V lose coverage (cov80 ≈ 0.66–0.83).
- DiffusionEps gets much worse (we have not tested why).

### Follow-up: is the MDN vs diffusion/flow ordering robust? (`code/exp_nongauss_followup.py`, 5 seeds)
Missing-region W1 at `sep` = 0.5 / 1.0:

| training points (steps) | GaussMLP | MDN | Flow | DiffusionV | DiffusionEps |
|---|---|---|---|---|---|
| 500 (12k) | .514 / .761 | .506 / .703 | .465 / .715 | .457 / .721 | .576 / .952 |
| 1000 (12k) | .451 / .691 | .435 / .550 | .410 / .671 | .407 / .637 | .458 / .719 |
| 2500 (12k) | .345 / .571 | .288 / .360 | .304 / .510 | .267 / .465 | .242 / .393 |
| 5000 (12k) | .288 / .527 | .220 / .266 | .256 / .361 | .187 / .323 | .186 / .316 |
| 10000 (12k) | .242 / .473 | .191 / .226 | .176 / .270 | .142 / .245 | .165 / .288 |
| 5000 (30k) | – | .222 / .272 | .249 / .350 | .193 / .328 | .187 / .314 |

- At `sep=1.0` the MDN has the lowest mean W1 at every training-set size; the margin is small at 500 points and, against V, at 10000.
- At `sep=0.5` V is better than the MDN at every size; Eps is better from 2500 points up but worse below.
- Training 2.5x longer changes little, so the ordering is not a training-length artefact.
- Components (5000 points, missing W1 at `sep=1.0`): K=2: .399, K=5: .266, K=10: .275. K=2 matches the true number of modes but is clearly worse on the missing region (observed: .153 vs .144); we have not tested why.

Width of the missing band `|s-u| <= w` (5000 points, 12k steps), missing-region W1 at `sep` = 0.5 / 1.0:

| w | GaussMLP | MDN | Flow | DiffusionV | DiffusionEps |
|---|---|---|---|---|---|
| 0.05 | .234 / .501 | .117 / .165 | .171 / .231 | .128 / .202 | .149 / .251 |
| 0.15 | .288 / .527 | .220 / .266 | .256 / .361 | .187 / .323 | .186 / .316 |
| 0.25 | .491 / .655 | .433 / .521 | .441 / .644 | .414 / .581 | .435 / .661 |
| 0.35 | .545 / .806 | .537 / .703 | .520 / .783 | .519 / .748 | .554 / .901 |

- At `sep=1.0` the MDN beats Flow, V and Eps at every width, in all 5 seeds.
- Every model degrades sharply as the band widens. At `sep=0.5` and `w=0.35` they are all within 0.52–0.55, so model choice matters little once the gap is large.
- Figure: `figures/fig_nongauss_followup.png`.

### Standardisation strength (`run_std.py --alpha`, `analyze_std.py`, 3 seeds; `widefield/results/std_alpha_tables.md`)
Responses are divided by `sd**alpha` inside each model (0 = raw, 1 = fully standardised); `alpha` is chosen per model and condition by **validation** ES. Held-out ES (global temperature):

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 0.854 (1.0) | 0.554 (1.0) | 0.772 (0.5) | 0.563 (1.0) |
| LowRankGauss | 0.872 (0) | 0.553 (1.0) | 0.784 (0.25) | 0.558 (0) |
| Flow | 0.855 (0.75) | 0.554 (0.75) | 0.759 (0.75) | 0.547 (0.75) |
| Diffusion (x0) | 0.904 (0.25) | 0.559 (0.25) | 0.801 (0.25) | 0.578 (0.75) |
| DiffusionV | 0.856 (0.75) | 0.545 (0.75) | 0.761 (0.75) | 0.550 (0.75) |
| DiffusionEps | 0.942 (0.25) | 0.678 (0.5) | 0.834 (0.25) | 0.706 (0.5) |
| DiffusionSNR | 0.923 (0) | 0.585 (0) | 0.819 (0) | 0.614 (0) |

- With partial standardisation DiffusionV is level with Flow and the Gaussian baselines (best on m1 mid, within 0.003 of the best elsewhere). Differences among the top models are ≤ 0.01 ES.
- This sweep was designed after seeing earlier held-out results, so treat it as exploratory until the 10-new-seed confirmation (`confirm_std.py`).

### Confirmation on 10 new seeds (`confirm_std.py`, `analyze_confirm.py`; `widefield/results/confirm_tables.md`)
`alpha` fixed in advance to the validation-selected values above; held-out ES, global temperature:

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| GaussMLP | 0.850 | 0.553 | 0.768 | 0.562 |
| LowRankGauss | 0.873 | 0.552 | 0.781 | 0.560 |
| Flow | 0.854 | 0.547 | 0.763 | 0.550 |
| DiffusionV | 0.849 | 0.549 | 0.767 | 0.550 |

- DiffusionV is level with Flow (differences ≤ 0.005, sign depends on the condition).
- Against GaussMLP, V is better on both `mid` conditions (−0.004, −0.012; trial-bootstrap CI excludes 0) and tied on `high`. Against LowRankGauss it is better in 3 of 4 and marginally so on m1 mid.
- So the earlier 128-PC deficit of v-prediction was largely a data-scaling problem. The result is parity with Flow, not a clear diffusion advantage. CIs resample trials after averaging seeds.

### Calibrated baselines and use of the brain state (`baselines_state.py`, 5 seeds; `widefield/results/basestate_*.jsonl`)
All models get the same validation-fitted global temperature. "Gain" = held-out ES with the state of another held-out trial (different image) minus ES with the true state.

| model (`alpha`) | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| ImgMean (no state) | 0.935 | 0.582 | 0.855 | 0.588 |
| GaussMLP, no state (1.0) | 0.931 | 0.577 | 0.852 | 0.585 |
| LinGauss | 0.865 (gain .138) | 0.578 (.027) | 0.763 (.124) | 0.583 (.033) |
| GaussMLP (selected) | 0.849 (.100) | 0.554 (.039) | 0.769 (.067) | 0.562 (.053) |
| Flow (0) | 0.864 (.135) | 0.578 (.026) | 0.761 (.098) | 0.568 (.034) |
| Flow (0.75) | 0.855 (.094) | 0.551 (.032) | 0.762 (.081) | 0.547 (.050) |
| DiffusionV (0) | 0.925 (.049) | 0.586 (.018) | 0.833 (.047) | 0.593 (.022) |
| DiffusionV (0.75) | 0.855 (.088) | 0.548 (.028) | 0.766 (.077) | 0.549 (.046) |

- **A linear-Gaussian model is a strong baseline.** It ties the neural models on mouse2 `high` (0.763 vs 0.762-0.769), trails by about 0.01 on mouse1 `high`, and trails by 0.02-0.04 on `mid`.
- Unstandardised DiffusionV barely beats the no-state baselines and uses the state much less than Flow does. Standardisation raises its gain by about 1.6-2x, which goes with the ES improvement.
- The gain also measures how much a wrong state hurts, so a larger gain (LinGauss on `high`) does not by itself mean better use of the state.

### Linear mean + neural residual (`run_residual.py`, `analyze_residual.py`, 10 seeds; `widefield/results/residual_tables.md`)
A closed-form linear-Gaussian model predicts the mean and a neural model learns the distribution of the residuals. `alpha` and seeds match the confirmation run. Held-out ES:

| model | m1 high | m1 mid | m2 high | m2 mid |
|---|---|---|---|---|
| LinGauss | 0.866 | 0.578 | 0.763 | 0.582 |
| GaussMLP plain / hybrid | 0.850 / **0.819** | 0.553 / 0.551 | 0.768 / **0.732** | 0.562 / 0.550 |
| Flow plain / hybrid | 0.854 / 0.836 | 0.547 / 0.547 | 0.763 / 0.735 | 0.550 / 0.551 |
| DiffusionV plain / hybrid | 0.849 / 0.833 | 0.549 / 0.547 | 0.767 / 0.736 | 0.550 / 0.554 |

- On `high` (state extrapolation) every hybrid beats its plain model (-0.017 to -0.036) and LinGauss (-0.027 to -0.047); trial-bootstrap CIs exclude 0.
- On `mid` (interpolation) there is little change: only GaussMLP on m2 improves (-0.012), and DiffusionV on m2 gets slightly worse (+0.004).
- The Gaussian residual model is level with or better than the flow/diffusion residual models, so this gain comes from the mean structure, not the distribution family.
- Exploratory: these test sets had been examined many times before. `run_newsplit.py` repeats the comparison on state ranges not used before.

### Hybrid on unused state hold-outs (`run_newsplit.py`, `analyze_newsplit.py`, 5 seeds; `widefield/results/newsplit_tables.md`)
State ranges `low` (0-25th percentile) and `high40` (60-100th) had not been used for any earlier choice; settings were fixed before the run (`high40` overlaps `high`, so only `low` is a disjoint test set). Held-out ES:

| model | m1 low | m2 low | m1 high40 | m2 high40 |
|---|---|---|---|---|
| LinGauss | 0.786 | 0.814 | 0.780 | 0.713 |
| GaussMLP plain / hybrid | 0.808 / **0.770** | 0.824 / **0.787** | 0.771 / 0.756 | 0.714 / **0.681** |
| Flow plain / hybrid | 0.813 / 0.779 | 0.814 / 0.793 | 0.769 / 0.762 | 0.701 / 0.684 |
| DiffusionV plain / hybrid | 0.823 / 0.766 | 0.806 / 0.792 | 0.769 / **0.752** | 0.712 / 0.681 |

- The hybrid beats its plain model in all 12 comparisons (trial-bootstrap CIs exclude 0).
- It beats LinGauss in 11 of 12 (Flow on m1 `low`: CI includes 0). Plain neural models are not reliably better than LinGauss; on m1 `low` all three are worse.

### Why the hybrid helps (`run_ablate.py`, `analyze_ablate.py`, GaussMLP, 5 seeds; `widefield/results/ablate_tables.md`)
| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| plain | 0.848 | 0.769 | 0.808 | 0.824 | 0.771 | 0.714 | 0.551 | 0.562 |
| image-mean + neural residual | 0.839 | 0.768 | 0.812 | 0.812 | 0.768 | 0.714 | 0.554 | 0.556 |
| LinGauss + neural residual | **0.820** | **0.732** | **0.770** | **0.787** | **0.756** | **0.681** | 0.551 | **0.549** |
| joint (trainable linear skip) | 0.841 | 0.754 | 0.806 | 0.798 | 0.765 | 0.699 | 0.550 | 0.556 |

- The **linear state term** is what helps: LinGauss residuals beat image-mean residuals on all 8 splits (CIs exclude 0), by much more outside `mid`.
- The neural residual still needs the state: removing it is worse on all 8 splits (+0.015 to +0.046, CIs exclude 0). Scores with LinGauss mean and a state-free residual net, in the table's column order: 0.866, 0.765, 0.786, 0.816, 0.782, 0.716, 0.576, 0.581.
- A linear skip trained jointly with the network improves on plain everywhere, but is worse than the two-stage fit on 7 of 8 splits (tied on m1 `mid`). A plausible reason, not tested, is that the MLP absorbs part of the state dependence before the linear path does.

### The paper's x0 diffusion with a linear mean (`run_x0hybrid.py`, `analyze_x0hybrid.py`, 5 seeds; `widefield/results/x0hybrid_tables.md`)
| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| x0 plain | 0.906 | 0.807 | 0.889 | 0.862 | 0.849 | 0.772 | 0.560 | 0.579 |
| x0 hybrid | 0.909 | 0.816 | 0.822 | 0.854 | 0.803 | 0.740 | 0.567 | 0.566 |

- With `alpha` copied from the plain model (table above), the hybrid helps x0 on only 4 of 8 splits. That setting is not suited to the hybrid; see the corrected result below.

**Corrected: `alpha` re-selected for the hybrid by validation ES** (`run_x0hybrid.py --alphas`, `analyze_x0sweep.py`; `widefield/results/x0sweep_tables.md`)

| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| x0 hybrid, re-selected | 0.880 | 0.791 | 0.819 | 0.817 | 0.790 | 0.723 | 0.552 | 0.564 |

- The linear mean now improves x0 on all 8 splits (-0.008 to -0.070, CIs exclude 0).
- x0 is still behind the hybrid GaussMLP on 7 of 8 (+0.015 to +0.060) and tied on m1 `mid`.

### Hybrid on a second state axis and with less data (`run_extra.py`, `analyze_extra.py`, 5 seeds; `widefield/results/extra_tables.md`)
Settings were fixed before the run. Held-out ES, plain / hybrid.

**A. Hold-outs on state PC2** (all earlier splits used PC1; top or bottom 25% per image):

| model | m1 PC2 high | m2 PC2 high | m1 PC2 low | m2 PC2 low |
|---|---|---|---|---|
| LinGauss | 0.823 | 0.772 | 0.774 | 0.812 |
| GaussMLP | 0.819 / 0.795 | 0.780 / 0.744 | 0.760 / **0.740** | 0.808 / **0.780** |
| Flow | 0.811 / 0.800 | 0.751 / **0.739** | 0.748 / 0.746 | 0.799 / 0.781 |
| DiffusionV | 0.816 / 0.804 | 0.750 / 0.742 | 0.753 / 0.745 | 0.800 / 0.788 |

- The hybrid has the lower mean in all 12 comparisons, and the trial-bootstrap CI excludes 0 in 11 (not Flow on m1 PC2 low, -0.002). It beats LinGauss in all 12 (CIs exclude 0).
- These splits use a new state axis but the same recordings, so held-out trials overlap those of earlier splits.

**B. Fewer training trials, `low` split** (validation set kept whole; 100% = 3744 trials):

| model | m1 10% | m1 25% | m1 50% | m1 100% | m2 10% | m2 25% | m2 50% | m2 100% |
|---|---|---|---|---|---|---|---|---|
| LinGauss | 0.880 | 0.821 | 0.800 | 0.786 | 0.900 | 0.845 | 0.826 | 0.814 |
| GaussMLP | 0.872 / 0.871 | 0.841 / 0.806 | 0.829 / 0.788 | 0.808 / 0.770 | 0.894 / 0.899 | 0.866 / 0.835 | 0.856 / 0.816 | 0.824 / 0.787 |
| Flow | 0.855 / 0.866 | 0.840 / 0.824 | 0.828 / 0.804 | 0.813 / 0.779 | 0.858 / 0.878 | 0.840 / 0.838 | 0.830 / 0.821 | 0.814 / 0.793 |
| DiffusionV | 0.860 / 0.865 | 0.853 / 0.818 | 0.842 / 0.798 | 0.823 / 0.766 | 0.862 / 0.886 | 0.843 / 0.838 | 0.830 / 0.819 | 0.806 / 0.792 |

- **At 50% and 100%** the hybrid beats the plain model in all 12 comparisons (CIs exclude 0). At 25% it has the lower mean in all 6, with CIs excluding 0 in 4 (not Flow or DiffusionV on m2).
- **At 10% (374 trials) the gain disappears.** Four of six comparisons are ties, and the hybrid is worse for Flow and DiffusionV on m2 (+0.020, +0.024; CIs exclude 0). Plain Flow and DiffusionV also beat LinGauss there on both mice.
- A plausible reason, not tested: with so few trials the linear mean (94 inputs) is itself poorly estimated, and the residual model inherits its errors.

The per-run `.npz` files behind the trial-bootstrap intervals are in `/scratch/zab2006/project3_npz/` (the `widefield/results/*_npz` entries are links there; `/scratch` is not backed up).
