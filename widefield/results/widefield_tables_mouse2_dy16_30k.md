## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| GaussMLP | 5 | 2.663 ± 0.013 | 0.997 ± 0.005 | 0.740 ± 0.006 | 0.840 ± 0.013 | 2.418 ± 0.012 | 0.773 ± 0.006 |
| Flow | 5 | 2.644 ± 0.009 | 0.985 ± 0.002 | 0.710 ± 0.002 | 0.783 ± 0.007 | 2.386 ± 0.011 | 0.765 ± 0.003 |
| DiffusionV | 5 | 2.653 ± 0.004 | 0.987 ± 0.001 | 0.734 ± 0.001 | 0.819 ± 0.003 | 2.413 ± 0.006 | 0.785 ± 0.003 |
| DiffusionEps | 5 | 2.818 ± 0.030 | 1.073 ± 0.015 | 0.799 ± 0.012 | 1.036 ± 0.036 | 2.479 ± 0.016 | 0.838 ± 0.007 |
| DiffusionSNR | 5 | 2.799 ± 0.028 | 1.030 ± 0.006 | 0.721 ± 0.020 | 0.843 ± 0.036 | 2.583 ± 0.017 | 0.801 ± 0.008 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| Flow − GaussMLP | -0.0189 | [-0.0254, -0.0124] |
| DiffusionV − GaussMLP | -0.0100 | [-0.0155, -0.0042] |
| DiffusionV − Flow | +0.0089 | [+0.0042, +0.0139] |
| DiffusionSNR − GaussMLP | +0.1354 | [+0.1245, +0.1472] |
| DiffusionSNR − Flow | +0.1543 | [+0.1406, +0.1686] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| GaussMLP | 5 | 2.207 ± 0.008 | 0.823 ± 0.002 | 0.784 ± 0.006 | 0.943 ± 0.014 | 2.523 ± 0.010 | 0.761 ± 0.007 |
| Flow | 5 | 2.192 ± 0.001 | 0.817 ± 0.001 | 0.801 ± 0.004 | 0.989 ± 0.009 | 2.498 ± 0.013 | 0.768 ± 0.003 |
| DiffusionV | 5 | 2.233 ± 0.009 | 0.825 ± 0.002 | 0.835 ± 0.003 | 1.073 ± 0.011 | 2.544 ± 0.007 | 0.793 ± 0.004 |
| DiffusionEps | 5 | 2.260 ± 0.006 | 0.839 ± 0.002 | 0.863 ± 0.002 | 1.279 ± 0.009 | 2.584 ± 0.011 | 0.841 ± 0.003 |
| DiffusionSNR | 5 | 2.397 ± 0.023 | 0.882 ± 0.009 | 0.846 ± 0.007 | 1.152 ± 0.023 | 2.705 ± 0.029 | 0.805 ± 0.007 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| Flow − GaussMLP | -0.0148 | [-0.0193, -0.0101] |
| DiffusionV − GaussMLP | +0.0259 | [+0.0210, +0.0310] |
| DiffusionV − Flow | +0.0407 | [+0.0369, +0.0444] |
| DiffusionSNR − GaussMLP | +0.1896 | [+0.1780, +0.2008] |
| DiffusionSNR − Flow | +0.2044 | [+0.1923, +0.2180] |

