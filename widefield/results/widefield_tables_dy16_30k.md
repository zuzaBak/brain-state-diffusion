## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| GaussMLP | 5 | 2.842 ± 0.007 | 1.083 ± 0.002 | 0.736 ± 0.004 | 0.788 ± 0.011 | 2.395 ± 0.005 | 0.776 ± 0.006 |
| Flow | 5 | 2.874 ± 0.007 | 1.081 ± 0.004 | 0.689 ± 0.002 | 0.700 ± 0.006 | 2.381 ± 0.006 | 0.767 ± 0.005 |
| DiffusionV | 5 | 2.880 ± 0.004 | 1.085 ± 0.002 | 0.727 ± 0.003 | 0.761 ± 0.004 | 2.406 ± 0.004 | 0.794 ± 0.003 |
| DiffusionEps | 5 | 2.992 ± 0.026 | 1.160 ± 0.017 | 0.788 ± 0.009 | 0.971 ± 0.015 | 2.475 ± 0.016 | 0.841 ± 0.005 |
| DiffusionSNR | 5 | 3.039 ± 0.027 | 1.114 ± 0.006 | 0.667 ± 0.012 | 0.696 ± 0.016 | 2.520 ± 0.021 | 0.796 ± 0.005 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| Flow − GaussMLP | +0.0321 | [+0.0238, +0.0406] |
| DiffusionV − GaussMLP | +0.0381 | [+0.0311, +0.0453] |
| DiffusionV − Flow | +0.0060 | [+0.0010, +0.0108] |
| DiffusionSNR − GaussMLP | +0.1973 | [+0.1815, +0.2128] |
| DiffusionSNR − Flow | +0.1651 | [+0.1519, +0.1781] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| GaussMLP | 5 | 2.184 ± 0.007 | 0.815 ± 0.002 | 0.788 ± 0.010 | 0.950 ± 0.018 | 2.575 ± 0.008 | 0.771 ± 0.007 |
| Flow | 5 | 2.158 ± 0.003 | 0.806 ± 0.001 | 0.802 ± 0.003 | 0.993 ± 0.003 | 2.554 ± 0.008 | 0.769 ± 0.003 |
| DiffusionV | 5 | 2.201 ± 0.010 | 0.814 ± 0.002 | 0.845 ± 0.004 | 1.099 ± 0.016 | 2.602 ± 0.009 | 0.796 ± 0.005 |
| DiffusionEps | 5 | 2.229 ± 0.004 | 0.826 ± 0.001 | 0.864 ± 0.004 | 1.283 ± 0.020 | 2.633 ± 0.008 | 0.844 ± 0.001 |
| DiffusionSNR | 5 | 2.329 ± 0.011 | 0.858 ± 0.005 | 0.856 ± 0.006 | 1.194 ± 0.012 | 2.733 ± 0.010 | 0.806 ± 0.006 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| Flow − GaussMLP | -0.0257 | [-0.0305, -0.0209] |
| DiffusionV − GaussMLP | +0.0171 | [+0.0124, +0.0219] |
| DiffusionV − Flow | +0.0428 | [+0.0384, +0.0471] |
| DiffusionSNR − GaussMLP | +0.1449 | [+0.1362, +0.1541] |
| DiffusionSNR − Flow | +0.1706 | [+0.1592, +0.1817] |

