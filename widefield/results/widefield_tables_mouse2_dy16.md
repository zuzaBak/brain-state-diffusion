## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 2.691 ± 0.002 | 1.003 ± 0.001 | 0.766 ± 0.002 | 0.881 ± 0.000 | 2.477 ± 0.005 | 0.806 ± 0.002 |
| LinGauss | 5 | 2.648 ± 0.002 | 0.984 ± 0.001 | 0.757 ± 0.001 | 0.873 ± 0.000 | 2.430 ± 0.005 | 0.797 ± 0.004 |
| GaussMLP-noState | 5 | 2.690 ± 0.003 | 1.002 ± 0.001 | 0.760 ± 0.003 | 0.882 ± 0.003 | 2.478 ± 0.006 | 0.803 ± 0.002 |
| GaussMLP | 5 | 2.665 ± 0.014 | 0.998 ± 0.005 | 0.738 ± 0.006 | 0.836 ± 0.014 | 2.415 ± 0.013 | 0.771 ± 0.005 |
| Flow | 5 | 2.646 ± 0.009 | 0.985 ± 0.002 | 0.708 ± 0.002 | 0.780 ± 0.006 | 2.387 ± 0.011 | 0.766 ± 0.003 |
| Diffusion | 5 | 2.985 ± 0.040 | 1.095 ± 0.016 | 0.569 ± 0.013 | 0.578 ± 0.021 | 2.560 ± 0.021 | 0.605 ± 0.006 |
| DiffusionV | 5 | 2.653 ± 0.004 | 0.987 ± 0.002 | 0.734 ± 0.001 | 0.820 ± 0.003 | 2.413 ± 0.006 | 0.785 ± 0.003 |
| DiffusionEps | 5 | 2.780 ± 0.012 | 1.052 ± 0.008 | 0.838 ± 0.005 | 1.209 ± 0.026 | 2.488 ± 0.009 | 0.861 ± 0.005 |
| LowRankGauss | 5 | 2.681 ± 0.007 | 0.995 ± 0.002 | 0.689 ± 0.005 | 0.757 ± 0.008 | 2.440 ± 0.006 | 0.728 ± 0.003 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0262 | [-0.0391, -0.0124] |
| GaussMLP − GaussMLP-noState | -0.0246 | [-0.0382, -0.0122] |
| GaussMLP − LinGauss | +0.0172 | [+0.0050, +0.0296] |
| Flow − GaussMLP | -0.0193 | [-0.0252, -0.0132] |
| DiffusionV − GaussMLP | -0.0118 | [-0.0172, -0.0060] |
| DiffusionV − Flow | +0.0074 | [+0.0026, +0.0122] |
| DiffusionV − Diffusion | -0.3317 | [-0.3623, -0.3032] |
| DiffusionEps − Diffusion | -0.2050 | [-0.2279, -0.1824] |
| LowRankGauss − GaussMLP | +0.0158 | [+0.0119, +0.0197] |
| LowRankGauss − Flow | +0.0350 | [+0.0281, +0.0417] |
| LowRankGauss − DiffusionV | +0.0276 | [+0.0212, +0.0338] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 2.257 ± 0.003 | 0.833 ± 0.001 | 0.850 ± 0.002 | 1.118 ± 0.002 | 2.596 ± 0.003 | 0.806 ± 0.002 |
| LinGauss | 5 | 2.222 ± 0.003 | 0.820 ± 0.001 | 0.844 ± 0.002 | 1.102 ± 0.002 | 2.544 ± 0.004 | 0.799 ± 0.002 |
| GaussMLP-noState | 5 | 2.255 ± 0.002 | 0.831 ± 0.001 | 0.847 ± 0.002 | 1.120 ± 0.003 | 2.596 ± 0.006 | 0.800 ± 0.002 |
| GaussMLP | 5 | 2.207 ± 0.008 | 0.823 ± 0.002 | 0.785 ± 0.006 | 0.945 ± 0.013 | 2.523 ± 0.010 | 0.762 ± 0.006 |
| Flow | 5 | 2.193 ± 0.001 | 0.817 ± 0.001 | 0.802 ± 0.004 | 0.991 ± 0.009 | 2.499 ± 0.013 | 0.769 ± 0.003 |
| Diffusion | 5 | 2.298 ± 0.007 | 0.836 ± 0.004 | 0.623 ± 0.009 | 0.689 ± 0.015 | 2.660 ± 0.010 | 0.598 ± 0.008 |
| DiffusionV | 5 | 2.233 ± 0.009 | 0.826 ± 0.002 | 0.835 ± 0.003 | 1.074 ± 0.011 | 2.544 ± 0.007 | 0.793 ± 0.004 |
| DiffusionEps | 5 | 2.281 ± 0.005 | 0.843 ± 0.001 | 0.878 ± 0.004 | 1.380 ± 0.020 | 2.605 ± 0.011 | 0.859 ± 0.005 |
| LowRankGauss | 5 | 2.220 ± 0.007 | 0.824 ± 0.003 | 0.732 ± 0.015 | 0.843 ± 0.026 | 2.544 ± 0.006 | 0.706 ± 0.015 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0505 | [-0.0611, -0.0406] |
| GaussMLP − GaussMLP-noState | -0.0475 | [-0.0569, -0.0383] |
| GaussMLP − LinGauss | -0.0154 | [-0.0232, -0.0076] |
| Flow − GaussMLP | -0.0140 | [-0.0187, -0.0094] |
| DiffusionV − GaussMLP | +0.0264 | [+0.0215, +0.0312] |
| DiffusionV − Flow | +0.0403 | [+0.0368, +0.0440] |
| DiffusionV − Diffusion | -0.0647 | [-0.0778, -0.0529] |
| DiffusionEps − Diffusion | -0.0169 | [-0.0293, -0.0046] |
| LowRankGauss − GaussMLP | +0.0131 | [+0.0094, +0.0169] |
| LowRankGauss − Flow | +0.0270 | [+0.0223, +0.0320] |
| LowRankGauss − DiffusionV | -0.0133 | [-0.0190, -0.0071] |

## No held-out pairings (upper bound), observed-region test energy score

| model | ES |
|---|---|
| ImgMean | 2.515 ± 0.002 |
| LinGauss | 2.467 ± 0.002 |
| GaussMLP-noState | 2.517 ± 0.004 |
| GaussMLP | 2.443 ± 0.004 |
| Flow | 2.427 ± 0.004 |
| Diffusion | 2.547 ± 0.007 |
| DiffusionV | 2.460 ± 0.004 |
| DiffusionEps | 2.520 ± 0.005 |

