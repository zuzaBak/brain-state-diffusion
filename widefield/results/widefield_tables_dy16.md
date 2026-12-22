## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 2.896 ± 0.001 | 1.096 ± 0.000 | 0.753 ± 0.001 | 0.806 ± 0.000 | 2.430 ± 0.002 | 0.811 ± 0.002 |
| LinGauss | 5 | 2.849 ± 0.001 | 1.069 ± 0.000 | 0.742 ± 0.001 | 0.804 ± 0.000 | 2.393 ± 0.002 | 0.801 ± 0.003 |
| GaussMLP-noState | 5 | 2.896 ± 0.001 | 1.095 ± 0.000 | 0.749 ± 0.002 | 0.806 ± 0.002 | 2.432 ± 0.005 | 0.806 ± 0.004 |
| GaussMLP | 5 | 2.842 ± 0.007 | 1.083 ± 0.002 | 0.737 ± 0.004 | 0.789 ± 0.011 | 2.396 ± 0.005 | 0.776 ± 0.006 |
| Flow | 5 | 2.876 ± 0.007 | 1.081 ± 0.004 | 0.688 ± 0.002 | 0.697 ± 0.005 | 2.382 ± 0.006 | 0.768 ± 0.004 |
| Diffusion | 5 | 3.115 ± 0.041 | 1.143 ± 0.011 | 0.547 ± 0.031 | 0.543 ± 0.042 | 2.529 ± 0.018 | 0.607 ± 0.005 |
| DiffusionV | 5 | 2.880 ± 0.004 | 1.085 ± 0.002 | 0.728 ± 0.003 | 0.762 ± 0.004 | 2.407 ± 0.004 | 0.794 ± 0.003 |
| DiffusionEps | 5 | 2.938 ± 0.021 | 1.138 ± 0.013 | 0.804 ± 0.010 | 1.070 ± 0.035 | 2.468 ± 0.011 | 0.862 ± 0.003 |
| LowRankGauss | 5 | 2.874 ± 0.008 | 1.083 ± 0.002 | 0.678 ± 0.007 | 0.694 ± 0.012 | 2.409 ± 0.007 | 0.733 ± 0.006 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0542 | [-0.0666, -0.0410] |
| GaussMLP − GaussMLP-noState | -0.0544 | [-0.0668, -0.0417] |
| GaussMLP − LinGauss | -0.0072 | [-0.0173, +0.0032] |
| Flow − GaussMLP | +0.0341 | [+0.0251, +0.0429] |
| DiffusionV − GaussMLP | +0.0385 | [+0.0314, +0.0454] |
| DiffusionV − Flow | +0.0044 | [-0.0005, +0.0094] |
| DiffusionV − Diffusion | -0.2341 | [-0.2514, -0.2168] |
| DiffusionEps − Diffusion | -0.1766 | [-0.1931, -0.1603] |
| LowRankGauss − GaussMLP | +0.0324 | [+0.0281, +0.0367] |
| LowRankGauss − Flow | -0.0017 | [-0.0095, +0.0062] |
| LowRankGauss − DiffusionV | -0.0060 | [-0.0128, +0.0001] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 2.234 ± 0.003 | 0.821 ± 0.001 | 0.865 ± 0.000 | 1.173 ± 0.002 | 2.665 ± 0.004 | 0.809 ± 0.001 |
| LinGauss | 5 | 2.203 ± 0.003 | 0.810 ± 0.001 | 0.859 ± 0.001 | 1.149 ± 0.002 | 2.600 ± 0.003 | 0.803 ± 0.002 |
| GaussMLP-noState | 5 | 2.232 ± 0.001 | 0.819 ± 0.001 | 0.861 ± 0.002 | 1.172 ± 0.004 | 2.659 ± 0.004 | 0.808 ± 0.001 |
| GaussMLP | 5 | 2.181 ± 0.009 | 0.814 ± 0.003 | 0.784 ± 0.014 | 0.942 ± 0.026 | 2.574 ± 0.009 | 0.767 ± 0.010 |
| Flow | 5 | 2.158 ± 0.003 | 0.806 ± 0.001 | 0.801 ± 0.003 | 0.992 ± 0.005 | 2.555 ± 0.008 | 0.768 ± 0.005 |
| Diffusion | 5 | 2.254 ± 0.007 | 0.822 ± 0.003 | 0.628 ± 0.016 | 0.706 ± 0.025 | 2.712 ± 0.013 | 0.612 ± 0.015 |
| DiffusionV | 5 | 2.201 ± 0.010 | 0.814 ± 0.002 | 0.846 ± 0.004 | 1.100 ± 0.016 | 2.602 ± 0.009 | 0.796 ± 0.005 |
| DiffusionEps | 5 | 2.243 ± 0.004 | 0.829 ± 0.002 | 0.881 ± 0.004 | 1.386 ± 0.026 | 2.643 ± 0.006 | 0.868 ± 0.002 |
| LowRankGauss | 5 | 2.193 ± 0.004 | 0.816 ± 0.002 | 0.745 ± 0.005 | 0.867 ± 0.009 | 2.590 ± 0.006 | 0.731 ± 0.003 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0531 | [-0.0625, -0.0441] |
| GaussMLP − GaussMLP-noState | -0.0514 | [-0.0592, -0.0435] |
| GaussMLP − LinGauss | -0.0226 | [-0.0310, -0.0141] |
| Flow − GaussMLP | -0.0224 | [-0.0268, -0.0178] |
| DiffusionV − GaussMLP | +0.0206 | [+0.0155, +0.0250] |
| DiffusionV − Flow | +0.0429 | [+0.0387, +0.0473] |
| DiffusionV − Diffusion | -0.0531 | [-0.0643, -0.0423] |
| DiffusionEps − Diffusion | -0.0114 | [-0.0228, +0.0003] |
| LowRankGauss − GaussMLP | +0.0123 | [+0.0094, +0.0152] |
| LowRankGauss − Flow | +0.0346 | [+0.0290, +0.0408] |
| LowRankGauss − DiffusionV | -0.0083 | [-0.0145, -0.0023] |

## No held-out pairings (upper bound), observed-region test energy score

| model | ES |
|---|---|
| ImgMean | 2.553 ± 0.005 |
| LinGauss | 2.496 ± 0.004 |
| GaussMLP-noState | 2.552 ± 0.003 |
| GaussMLP | 2.469 ± 0.008 |
| Flow | 2.454 ± 0.005 |
| Diffusion | 2.581 ± 0.014 |
| DiffusionV | 2.493 ± 0.006 |
| DiffusionEps | 2.535 ± 0.006 |

