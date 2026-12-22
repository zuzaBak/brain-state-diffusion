## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 0.844 ± 0.001 | 0.122 ± 0.000 | 0.762 ± 0.000 | 0.313 ± 0.000 | 0.719 ± 0.004 | 0.795 ± 0.000 |
| LinGauss | 3 | 0.764 ± 0.001 | 0.110 ± 0.000 | 0.757 ± 0.000 | 0.329 ± 0.001 | 0.663 ± 0.002 | 0.792 ± 0.001 |
| GaussMLP-noState | 3 | 0.835 ± 0.009 | 0.121 ± 0.001 | 0.871 ± 0.011 | 0.351 ± 0.013 | 0.709 ± 0.003 | 0.892 ± 0.010 |
| GaussMLP | 3 | 0.787 ± 0.015 | 0.117 ± 0.003 | 0.834 ± 0.005 | 0.320 ± 0.008 | 0.653 ± 0.003 | 0.864 ± 0.006 |
| Flow | 3 | 0.755 ± 0.004 | 0.108 ± 0.000 | 0.917 ± 0.011 | 0.463 ± 0.031 | 0.657 ± 0.001 | 0.938 ± 0.010 |
| Diffusion | 3 | 1.000 ± 0.002 | 0.114 ± 0.001 | 0.034 ± 0.003 | 0.017 ± 0.001 | 0.823 ± 0.010 | 0.042 ± 0.003 |
| DiffusionV | 3 | 0.822 ± 0.001 | 0.120 ± 0.000 | 0.859 ± 0.003 | 0.342 ± 0.003 | 0.707 ± 0.001 | 0.891 ± 0.001 |
| DiffusionEps | 3 | 0.914 ± 0.008 | 0.124 ± 0.006 | 0.984 ± 0.001 | 0.963 ± 0.056 | 0.892 ± 0.010 | 0.991 ± 0.000 |
| DiffusionSNR | 3 | 0.819 ± 0.002 | 0.118 ± 0.000 | 0.224 ± 0.003 | 0.216 ± 0.002 | 0.702 ± 0.003 | 0.260 ± 0.003 |
| LowRankGauss | 3 | 0.820 ± 0.022 | 0.121 ± 0.003 | 0.839 ± 0.010 | 0.300 ± 0.019 | 0.660 ± 0.007 | 0.861 ± 0.009 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0567 | [-0.0644, -0.0485] |
| GaussMLP − GaussMLP-noState | -0.0476 | [-0.0541, -0.0410] |
| GaussMLP − LinGauss | +0.0236 | [+0.0044, +0.0408] |
| Flow − GaussMLP | -0.0323 | [-0.0480, -0.0166] |
| DiffusionV − GaussMLP | +0.0348 | [+0.0284, +0.0411] |
| DiffusionV − Flow | +0.0671 | [+0.0508, +0.0838] |
| DiffusionV − Diffusion | -0.1785 | [-0.1955, -0.1624] |
| DiffusionEps − Diffusion | -0.0866 | [-0.1081, -0.0654] |
| DiffusionSNR − GaussMLP | +0.0324 | [+0.0265, +0.0389] |
| DiffusionSNR − Flow | +0.0647 | [+0.0497, +0.0792] |
| LowRankGauss − GaussMLP | +0.0333 | [+0.0289, +0.0379] |
| LowRankGauss − Flow | +0.0657 | [+0.0466, +0.0836] |
| LowRankGauss − DiffusionV | -0.0015 | [-0.0096, +0.0063] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 0.607 ± 0.001 | 0.083 ± 0.000 | 0.830 ± 0.000 | 0.487 ± 0.000 | 0.784 ± 0.005 | 0.792 ± 0.001 |
| LinGauss | 3 | 0.583 ± 0.001 | 0.081 ± 0.000 | 0.826 ± 0.000 | 0.476 ± 0.001 | 0.717 ± 0.003 | 0.789 ± 0.001 |
| GaussMLP-noState | 3 | 0.597 ± 0.003 | 0.083 ± 0.000 | 0.907 ± 0.001 | 0.529 ± 0.006 | 0.772 ± 0.003 | 0.881 ± 0.001 |
| GaussMLP | 3 | 0.559 ± 0.001 | 0.081 ± 0.000 | 0.876 ± 0.006 | 0.439 ± 0.014 | 0.704 ± 0.001 | 0.855 ± 0.006 |
| Flow | 3 | 0.580 ± 0.001 | 0.080 ± 0.000 | 0.947 ± 0.001 | 0.656 ± 0.005 | 0.712 ± 0.003 | 0.930 ± 0.001 |
| Diffusion | 3 | 0.722 ± 0.003 | 0.082 ± 0.001 | 0.040 ± 0.004 | 0.027 ± 0.001 | 0.911 ± 0.017 | 0.040 ± 0.003 |
| DiffusionV | 3 | 0.608 ± 0.001 | 0.085 ± 0.000 | 0.908 ± 0.001 | 0.524 ± 0.001 | 0.760 ± 0.003 | 0.887 ± 0.002 |
| DiffusionEps | 3 | 0.892 ± 0.052 | 0.103 ± 0.006 | 0.995 ± 0.000 | 1.261 ± 0.087 | 0.984 ± 0.043 | 0.991 ± 0.000 |
| DiffusionSNR | 3 | 0.614 ± 0.002 | 0.086 ± 0.000 | 0.276 ± 0.001 | 0.352 ± 0.002 | 0.755 ± 0.004 | 0.259 ± 0.002 |
| LowRankGauss | 3 | 0.558 ± 0.001 | 0.081 ± 0.000 | 0.871 ± 0.011 | 0.428 ± 0.024 | 0.711 ± 0.002 | 0.854 ± 0.010 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0489 | [-0.0556, -0.0423] |
| GaussMLP − GaussMLP-noState | -0.0380 | [-0.0437, -0.0325] |
| GaussMLP − LinGauss | -0.0244 | [-0.0301, -0.0186] |
| Flow − GaussMLP | +0.0212 | [+0.0156, +0.0268] |
| DiffusionV − GaussMLP | +0.0495 | [+0.0430, +0.0561] |
| DiffusionV − Flow | +0.0282 | [+0.0219, +0.0349] |
| DiffusionV − Diffusion | -0.1137 | [-0.1252, -0.1020] |
| DiffusionEps − Diffusion | +0.1706 | [+0.1522, +0.1885] |
| DiffusionSNR − GaussMLP | +0.0550 | [+0.0487, +0.0608] |
| DiffusionSNR − Flow | +0.0337 | [+0.0275, +0.0400] |
| LowRankGauss − GaussMLP | -0.0003 | [-0.0037, +0.0031] |
| LowRankGauss − Flow | -0.0216 | [-0.0266, -0.0162] |
| LowRankGauss − DiffusionV | -0.0498 | [-0.0561, -0.0438] |

