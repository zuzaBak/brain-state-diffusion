## HIGH-state pairings held out (per-image top quartile of state PC1): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 1.792 ± 0.002 | 1.170 ± 0.001 | 0.748 ± 0.002 | 0.749 ± 0.001 | 1.415 ± 0.004 | 0.830 ± 0.002 |
| LinGauss | 5 | 1.704 ± 0.002 | 1.086 ± 0.001 | 0.729 ± 0.000 | 0.754 ± 0.001 | 1.360 ± 0.004 | 0.813 ± 0.004 |
| GaussMLP-noState | 5 | 1.793 ± 0.003 | 1.168 ± 0.001 | 0.747 ± 0.001 | 0.756 ± 0.003 | 1.418 ± 0.003 | 0.832 ± 0.005 |
| GaussMLP | 5 | 1.690 ± 0.007 | 1.108 ± 0.007 | 0.724 ± 0.004 | 0.723 ± 0.008 | 1.345 ± 0.004 | 0.788 ± 0.004 |
| Flow | 5 | 1.732 ± 0.005 | 1.115 ± 0.003 | 0.670 ± 0.004 | 0.631 ± 0.004 | 1.346 ± 0.006 | 0.781 ± 0.004 |
| Diffusion | 5 | 1.878 ± 0.021 | 1.140 ± 0.014 | 0.452 ± 0.026 | 0.412 ± 0.034 | 1.467 ± 0.005 | 0.524 ± 0.025 |
| DiffusionV | 5 | 1.730 ± 0.004 | 1.120 ± 0.004 | 0.694 ± 0.009 | 0.658 ± 0.011 | 1.353 ± 0.001 | 0.796 ± 0.009 |
| DiffusionEps | 5 | 1.799 ± 0.031 | 1.214 ± 0.032 | 0.743 ± 0.015 | 0.858 ± 0.039 | 1.403 ± 0.005 | 0.789 ± 0.019 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), high:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.1027 | [-0.1177, -0.0870] |
| GaussMLP − GaussMLP-noState | -0.1032 | [-0.1183, -0.0883] |
| GaussMLP − LinGauss | -0.0139 | [-0.0260, -0.0019] |
| Flow − GaussMLP | +0.0421 | [+0.0341, +0.0504] |
| DiffusionV − GaussMLP | +0.0404 | [+0.0325, +0.0483] |
| DiffusionV − Flow | -0.0016 | [-0.0040, +0.0008] |
| DiffusionV − Diffusion | -0.1477 | [-0.1626, -0.1327] |
| DiffusionEps − Diffusion | -0.0787 | [-0.0947, -0.0631] |

## MID-state pairings held out (per-image 40-60th pct): mean ± std over seeds

| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |
|---|---|---|---|---|---|---|---|
| ImgMean | 5 | 1.268 ± 0.003 | 0.779 ± 0.002 | 0.897 ± 0.002 | 1.272 ± 0.002 | 1.585 ± 0.005 | 0.836 ± 0.004 |
| LinGauss | 5 | 1.221 ± 0.003 | 0.754 ± 0.002 | 0.882 ± 0.003 | 1.218 ± 0.002 | 1.493 ± 0.004 | 0.820 ± 0.005 |
| GaussMLP-noState | 5 | 1.263 ± 0.004 | 0.776 ± 0.002 | 0.893 ± 0.002 | 1.271 ± 0.003 | 1.575 ± 0.000 | 0.832 ± 0.004 |
| GaussMLP | 5 | 1.184 ± 0.005 | 0.753 ± 0.002 | 0.806 ± 0.005 | 0.966 ± 0.007 | 1.453 ± 0.004 | 0.787 ± 0.005 |
| Flow | 5 | 1.179 ± 0.002 | 0.749 ± 0.001 | 0.816 ± 0.004 | 1.021 ± 0.010 | 1.445 ± 0.003 | 0.786 ± 0.004 |
| Diffusion | 5 | 1.253 ± 0.004 | 0.768 ± 0.003 | 0.568 ± 0.022 | 0.612 ± 0.028 | 1.587 ± 0.009 | 0.549 ± 0.016 |
| DiffusionV | 5 | 1.193 ± 0.005 | 0.752 ± 0.001 | 0.844 ± 0.010 | 1.077 ± 0.028 | 1.468 ± 0.003 | 0.800 ± 0.009 |
| DiffusionEps | 5 | 1.216 ± 0.004 | 0.776 ± 0.002 | 0.793 ± 0.012 | 1.067 ± 0.025 | 1.505 ± 0.009 | 0.794 ± 0.013 |

Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), mid:

| comparison | ΔES | 95% CI |
|---|---|---|
| GaussMLP − ImgMean | -0.0832 | [-0.0927, -0.0740] |
| GaussMLP − GaussMLP-noState | -0.0791 | [-0.0872, -0.0712] |
| GaussMLP − LinGauss | -0.0362 | [-0.0443, -0.0279] |
| Flow − GaussMLP | -0.0055 | [-0.0092, -0.0018] |
| DiffusionV − GaussMLP | +0.0086 | [+0.0047, +0.0124] |
| DiffusionV − Flow | +0.0141 | [+0.0117, +0.0165] |
| DiffusionV − Diffusion | -0.0604 | [-0.0695, -0.0505] |
| DiffusionEps − Diffusion | -0.0372 | [-0.0463, -0.0280] |

## No held-out pairings (upper bound), observed-region test energy score

| model | ES |
|---|---|
| ImgMean | 1.511 ± 0.004 |
| LinGauss | 1.432 ± 0.003 |
| GaussMLP-noState | 1.507 ± 0.004 |
| GaussMLP | 1.396 ± 0.003 |
| Flow | 1.388 ± 0.003 |
| Diffusion | 1.497 ± 0.008 |
| DiffusionV | 1.405 ± 0.003 |
| DiffusionEps | 1.439 ± 0.004 |

## Data scaling (high-state held out), missing ES vs fraction of training trials

| frac | ImgMean | LinGauss | GaussMLP-noState | GaussMLP | Flow | Diffusion | DiffusionV | DiffusionEps |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 1.892 | 1.807 | 1.834 | 1.804 | 1.785 | 2.375 | 1.782 | 2.183 |
| 0.25 | 1.827 | 1.741 | 1.812 | 1.765 | 1.762 | 2.192 | 1.750 | 2.004 |
| 0.5 | 1.804 | 1.718 | 1.803 | 1.735 | 1.753 | 2.001 | 1.746 | 1.905 |
| 1.0 | 1.792 | 1.704 | 1.793 | 1.690 | 1.732 | 1.878 | 1.730 | 1.799 |

