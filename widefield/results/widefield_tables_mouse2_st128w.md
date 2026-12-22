## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 7.975 ± 0.001 | 1.022 ± 0.000 | 0.759 ± 0.000 | 0.903 ± 0.000 | 7.464 ± 0.004 | 0.793 ± 0.000 |
| LinGauss | 3 | 7.924 ± 0.001 | 1.015 ± 0.000 | 0.755 ± 0.000 | 0.893 ± 0.000 | 7.388 ± 0.004 | 0.790 ± 0.001 |
| GaussMLP | 3 | 8.083 ± 0.006 | 1.033 ± 0.001 | 0.698 ± 0.001 | 0.801 ± 0.003 | 7.468 ± 0.005 | 0.737 ± 0.000 |
| Flow | 3 | 7.993 ± 0.008 | 1.024 ± 0.001 | 0.734 ± 0.000 | 0.852 ± 0.001 | 7.447 ± 0.014 | 0.771 ± 0.001 |
| Diffusion | 3 | 9.764 ± 0.050 | 1.082 ± 0.005 | 0.318 ± 0.006 | 0.306 ± 0.006 | 8.897 ± 0.037 | 0.314 ± 0.007 |
| DiffusionV | 3 | 7.997 ± 0.003 | 1.025 ± 0.000 | 0.754 ± 0.001 | 0.894 ± 0.000 | 7.465 ± 0.011 | 0.790 ± 0.001 |
| DiffusionEps | 3 | 10.685 ± 0.003 | 1.145 ± 0.004 | 0.989 ± 0.001 | 2.183 ± 0.015 | 10.157 ± 0.014 | 0.990 ± 0.001 |
| DiffusionSNR | 3 | 8.322 ± 0.005 | 1.066 ± 0.001 | 0.812 ± 0.003 | 1.057 ± 0.007 | 7.850 ± 0.009 | 0.823 ± 0.001 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | +0.1088 | [+0.0961, +0.1215] |
| GaussMLP − LinGauss | +0.1597 | [+0.1480, +0.1724] |
| Flow − GaussMLP | -0.0905 | [-0.0987, -0.0831] |
| DiffusionV − GaussMLP | -0.0864 | [-0.0945, -0.0777] |
| DiffusionV − Flow | +0.0041 | [-0.0009, +0.0093] |
| DiffusionV − Diffusion | -1.7672 | [-1.8208, -1.7135] |
| DiffusionEps − Diffusion | +0.9211 | [+0.8450, +0.9946] |
| DiffusionSNR − GaussMLP | +0.2386 | [+0.2211, +0.2561] |
| DiffusionSNR − Flow | +0.3291 | [+0.3111, +0.3472] |

