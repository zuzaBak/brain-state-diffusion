## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 1.636 ± 0.001 | 1.039 ± 0.001 | 0.772 ± 0.001 | 0.862 ± 0.001 | 1.478 ± 0.003 | 0.820 ± 0.002 |
| LinGauss | 5 | 1.535 ± 0.002 | 0.968 ± 0.001 | 0.770 ± 0.002 | 0.875 ± 0.001 | 1.410 ± 0.001 | 0.807 ± 0.003 |
| GaussMLP-noState | 5 | 1.634 ± 0.001 | 1.037 ± 0.001 | 0.764 ± 0.002 | 0.859 ± 0.003 | 1.481 ± 0.006 | 0.814 ± 0.004 |
| GaussMLP | 5 | 1.544 ± 0.006 | 0.986 ± 0.004 | 0.725 ± 0.005 | 0.783 ± 0.010 | 1.378 ± 0.007 | 0.772 ± 0.012 |
| Flow | 5 | 1.551 ± 0.004 | 0.978 ± 0.004 | 0.692 ± 0.003 | 0.718 ± 0.003 | 1.375 ± 0.008 | 0.779 ± 0.003 |
| Diffusion | 5 | 1.780 ± 0.043 | 1.066 ± 0.040 | 0.449 ± 0.028 | 0.407 ± 0.032 | 1.504 ± 0.029 | 0.537 ± 0.021 |
| DiffusionV | 5 | 1.553 ± 0.006 | 0.983 ± 0.004 | 0.712 ± 0.007 | 0.745 ± 0.019 | 1.382 ± 0.011 | 0.784 ± 0.010 |
| DiffusionEps | 5 | 1.671 ± 0.032 | 1.085 ± 0.020 | 0.735 ± 0.024 | 0.874 ± 0.063 | 1.432 ± 0.018 | 0.782 ± 0.014 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0916 | [-0.1075, -0.0761] |
| GaussMLP − GaussMLP-noState | -0.0897 | [-0.1059, -0.0747] |
| GaussMLP − LinGauss | +0.0087 | [-0.0050, +0.0213] |
| Flow − GaussMLP | +0.0067 | [+0.0006, +0.0128] |
| DiffusionV − GaussMLP | +0.0091 | [+0.0038, +0.0147] |
| DiffusionV − Flow | +0.0024 | [-0.0012, +0.0060] |
| DiffusionV − Diffusion | -0.2268 | [-0.2486, -0.2049] |
| DiffusionEps − Diffusion | -0.1093 | [-0.1252, -0.0936] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 1.292 ± 0.002 | 0.802 ± 0.001 | 0.880 ± 0.003 | 1.196 ± 0.002 | 1.565 ± 0.003 | 0.821 ± 0.003 |
| LinGauss | 5 | 1.239 ± 0.002 | 0.767 ± 0.001 | 0.871 ± 0.003 | 1.170 ± 0.003 | 1.486 ± 0.003 | 0.808 ± 0.005 |
| GaussMLP-noState | 5 | 1.293 ± 0.003 | 0.802 ± 0.002 | 0.875 ± 0.003 | 1.188 ± 0.005 | 1.565 ± 0.003 | 0.816 ± 0.003 |
| GaussMLP | 5 | 1.220 ± 0.004 | 0.773 ± 0.002 | 0.803 ± 0.010 | 0.967 ± 0.021 | 1.455 ± 0.004 | 0.773 ± 0.009 |
| Flow | 5 | 1.212 ± 0.002 | 0.767 ± 0.001 | 0.808 ± 0.003 | 1.000 ± 0.008 | 1.447 ± 0.004 | 0.770 ± 0.004 |
| Diffusion | 5 | 1.282 ± 0.006 | 0.787 ± 0.005 | 0.601 ± 0.021 | 0.651 ± 0.029 | 1.567 ± 0.012 | 0.566 ± 0.019 |
| DiffusionV | 5 | 1.228 ± 0.008 | 0.772 ± 0.003 | 0.834 ± 0.008 | 1.050 ± 0.025 | 1.464 ± 0.007 | 0.785 ± 0.006 |
| DiffusionEps | 5 | 1.251 ± 0.005 | 0.794 ± 0.005 | 0.803 ± 0.017 | 1.079 ± 0.048 | 1.510 ± 0.010 | 0.784 ± 0.015 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0724 | [-0.0836, -0.0611] |
| GaussMLP − GaussMLP-noState | -0.0730 | [-0.0837, -0.0626] |
| GaussMLP − LinGauss | -0.0188 | [-0.0264, -0.0113] |
| Flow − GaussMLP | -0.0083 | [-0.0124, -0.0043] |
| DiffusionV − GaussMLP | +0.0077 | [+0.0040, +0.0114] |
| DiffusionV − Flow | +0.0160 | [+0.0135, +0.0189] |
| DiffusionV − Diffusion | -0.0543 | [-0.0636, -0.0454] |
| DiffusionEps − Diffusion | -0.0313 | [-0.0400, -0.0230] |

## No held-out pairings (upper bound), observed-region test energy score

| model | ES |
|---|---|
| ImgMean | 1.490 ± 0.003 |
| LinGauss | 1.419 ± 0.003 |
| GaussMLP-noState | 1.490 ± 0.004 |
| GaussMLP | 1.380 ± 0.002 |
| Flow | 1.374 ± 0.003 |
| Diffusion | 1.470 ± 0.016 |
| DiffusionV | 1.388 ± 0.005 |
| DiffusionEps | 1.424 ± 0.006 |

