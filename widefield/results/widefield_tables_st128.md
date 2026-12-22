## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 0.936 ± 0.001 | 0.141 ± 0.000 | 0.749 ± 0.000 | 0.260 ± 0.000 | 0.702 ± 0.001 | 0.795 ± 0.000 |
| LinGauss | 3 | 0.866 ± 0.001 | 0.125 ± 0.000 | 0.744 ± 0.000 | 0.278 ± 0.000 | 0.663 ± 0.002 | 0.791 ± 0.001 |
| GaussMLP-noState | 3 | 0.931 ± 0.004 | 0.140 ± 0.000 | 0.871 ± 0.009 | 0.298 ± 0.011 | 0.694 ± 0.002 | 0.903 ± 0.010 |
| GaussMLP | 3 | 0.910 ± 0.003 | 0.141 ± 0.001 | 0.836 ± 0.003 | 0.267 ± 0.002 | 0.668 ± 0.006 | 0.869 ± 0.002 |
| Flow | 3 | 0.862 ± 0.004 | 0.124 ± 0.000 | 0.920 ± 0.008 | 0.421 ± 0.019 | 0.661 ± 0.002 | 0.947 ± 0.008 |
| Diffusion | 3 | 1.101 ± 0.011 | 0.133 ± 0.001 | 0.054 ± 0.005 | 0.022 ± 0.002 | 0.848 ± 0.008 | 0.049 ± 0.004 |
| DiffusionV | 3 | 0.914 ± 0.001 | 0.137 ± 0.000 | 0.858 ± 0.002 | 0.292 ± 0.000 | 0.690 ± 0.002 | 0.900 ± 0.001 |
| DiffusionEps | 3 | 0.952 ± 0.034 | 0.131 ± 0.005 | 0.976 ± 0.002 | 0.787 ± 0.041 | 0.817 ± 0.018 | 0.990 ± 0.000 |
| DiffusionSNR | 3 | 0.923 ± 0.005 | 0.135 ± 0.000 | 0.220 ± 0.007 | 0.176 ± 0.004 | 0.686 ± 0.002 | 0.262 ± 0.003 |
| LowRankGauss | 3 | 0.889 ± 0.009 | 0.135 ± 0.002 | 0.840 ± 0.004 | 0.267 ± 0.004 | 0.660 ± 0.008 | 0.862 ± 0.004 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0257 | [-0.0324, -0.0189] |
| GaussMLP − GaussMLP-noState | -0.0205 | [-0.0264, -0.0148] |
| GaussMLP − LinGauss | +0.0445 | [+0.0241, +0.0639] |
| Flow − GaussMLP | -0.0484 | [-0.0689, -0.0279] |
| DiffusionV − GaussMLP | +0.0042 | [-0.0021, +0.0104] |
| DiffusionV − Flow | +0.0526 | [+0.0334, +0.0720] |
| DiffusionV − Diffusion | -0.1870 | [-0.2023, -0.1719] |
| DiffusionEps − Diffusion | -0.1494 | [-0.1721, -0.1255] |
| DiffusionSNR − GaussMLP | +0.0125 | [+0.0061, +0.0191] |
| DiffusionSNR − Flow | +0.0608 | [+0.0434, +0.0786] |
| LowRankGauss − GaussMLP | -0.0212 | [-0.0264, -0.0160] |
| LowRankGauss − Flow | +0.0272 | [+0.0100, +0.0439] |
| LowRankGauss − DiffusionV | -0.0254 | [-0.0325, -0.0183] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 3 | 0.606 ± 0.001 | 0.081 ± 0.000 | 0.847 ± 0.000 | 0.510 ± 0.002 | 0.815 ± 0.002 | 0.799 ± 0.001 |
| LinGauss | 3 | 0.578 ± 0.001 | 0.079 ± 0.000 | 0.844 ± 0.000 | 0.490 ± 0.002 | 0.753 ± 0.001 | 0.796 ± 0.000 |
| GaussMLP-noState | 3 | 0.592 ± 0.004 | 0.080 ± 0.000 | 0.929 ± 0.008 | 0.577 ± 0.021 | 0.804 ± 0.004 | 0.900 ± 0.008 |
| GaussMLP | 3 | 0.549 ± 0.000 | 0.079 ± 0.000 | 0.896 ± 0.001 | 0.463 ± 0.009 | 0.731 ± 0.006 | 0.874 ± 0.004 |
| Flow | 3 | 0.579 ± 0.001 | 0.079 ± 0.000 | 0.958 ± 0.005 | 0.688 ± 0.028 | 0.748 ± 0.001 | 0.940 ± 0.006 |
| Diffusion | 3 | 0.695 ± 0.005 | 0.079 ± 0.001 | 0.046 ± 0.003 | 0.030 ± 0.002 | 0.931 ± 0.012 | 0.045 ± 0.003 |
| DiffusionV | 3 | 0.590 ± 0.001 | 0.080 ± 0.000 | 0.925 ± 0.001 | 0.563 ± 0.003 | 0.785 ± 0.002 | 0.901 ± 0.001 |
| DiffusionEps | 3 | 0.886 ± 0.022 | 0.097 ± 0.003 | 0.996 ± 0.000 | 1.342 ± 0.052 | 1.002 ± 0.025 | 0.991 ± 0.000 |
| DiffusionSNR | 3 | 0.585 ± 0.001 | 0.082 ± 0.000 | 0.294 ± 0.002 | 0.387 ± 0.001 | 0.779 ± 0.003 | 0.272 ± 0.002 |
| LowRankGauss | 3 | 0.546 ± 0.002 | 0.078 ± 0.000 | 0.882 ± 0.001 | 0.431 ± 0.003 | 0.738 ± 0.005 | 0.861 ± 0.003 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0567 | [-0.0623, -0.0509] |
| GaussMLP − GaussMLP-noState | -0.0432 | [-0.0475, -0.0385] |
| GaussMLP − LinGauss | -0.0291 | [-0.0348, -0.0233] |
| Flow − GaussMLP | +0.0300 | [+0.0245, +0.0352] |
| DiffusionV − GaussMLP | +0.0412 | [+0.0365, +0.0457] |
| DiffusionV − Flow | +0.0112 | [+0.0062, +0.0159] |
| DiffusionV − Diffusion | -0.1048 | [-0.1157, -0.0936] |
| DiffusionEps − Diffusion | +0.1909 | [+0.1733, +0.2071] |
| DiffusionSNR − GaussMLP | +0.0354 | [+0.0312, +0.0394] |
| DiffusionSNR − Flow | +0.0054 | [-0.0002, +0.0106] |
| LowRankGauss − GaussMLP | -0.0029 | [-0.0059, +0.0002] |
| LowRankGauss − Flow | -0.0328 | [-0.0378, -0.0275] |
| LowRankGauss − DiffusionV | -0.0440 | [-0.0487, -0.0387] |

