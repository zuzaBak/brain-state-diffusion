## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 8.438 ± 0.004 | 1.099 ± 0.000 | 0.746 ± 0.000 | 0.825 ± 0.000 | 7.335 ± 0.002 | 0.791 ± 0.001 |
| LinGauss | 3 | 8.375 ± 0.003 | 1.090 ± 0.000 | 0.741 ± 0.000 | 0.817 ± 0.000 | 7.276 ± 0.002 | 0.787 ± 0.001 |
| GaussMLP | 3 | 8.421 ± 0.009 | 1.105 ± 0.001 | 0.709 ± 0.003 | 0.775 ± 0.006 | 7.329 ± 0.007 | 0.739 ± 0.002 |
| Flow | 3 | 8.416 ± 0.011 | 1.097 ± 0.001 | 0.728 ± 0.001 | 0.791 ± 0.002 | 7.299 ± 0.009 | 0.771 ± 0.000 |
| Diffusion | 3 | 10.107 ± 0.021 | 1.143 ± 0.003 | 0.320 ± 0.008 | 0.286 ± 0.007 | 8.700 ± 0.015 | 0.326 ± 0.006 |
| DiffusionV | 3 | 8.422 ± 0.003 | 1.097 ± 0.000 | 0.742 ± 0.000 | 0.819 ± 0.001 | 7.314 ± 0.007 | 0.787 ± 0.001 |
| DiffusionEps | 3 | 10.654 ± 0.042 | 1.189 ± 0.001 | 0.980 ± 0.001 | 2.022 ± 0.023 | 9.899 ± 0.040 | 0.990 ± 0.001 |
| DiffusionSNR | 3 | 8.651 ± 0.006 | 1.129 ± 0.001 | 0.794 ± 0.003 | 0.958 ± 0.008 | 7.612 ± 0.004 | 0.821 ± 0.003 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0170 | [-0.0320, -0.0027] |
| GaussMLP − LinGauss | +0.0466 | [+0.0340, +0.0589] |
| Flow − GaussMLP | -0.0057 | [-0.0150, +0.0043] |
| DiffusionV − GaussMLP | +0.0004 | [-0.0088, +0.0101] |
| DiffusionV − Flow | +0.0060 | [+0.0012, +0.0105] |
| DiffusionV − Diffusion | -1.6855 | [-1.7382, -1.6320] |
| DiffusionEps − Diffusion | +0.5464 | [+0.4434, +0.6519] |
| DiffusionSNR − GaussMLP | +0.2297 | [+0.2138, +0.2469] |
| DiffusionSNR − Flow | +0.2354 | [+0.2173, +0.2522] |

