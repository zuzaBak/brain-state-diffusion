# Hybrid: linear mean + neural residual, 10 seeds, held-out ES (global temperature)

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| LinGauss (uncalibrated; its fitted temperature is 1.0) | 0.866 | 0.578 | 0.763 | 0.582 |
| GaussMLP plain | 0.850 | 0.553 | 0.768 | 0.562 |
| GaussMLP hybrid | 0.819 ± 0.003 | 0.551 ± 0.002 | 0.732 ± 0.003 | 0.550 ± 0.003 |
| Flow plain | 0.854 | 0.547 | 0.763 | 0.550 |
| Flow hybrid | 0.836 ± 0.004 | 0.547 ± 0.001 | 0.735 ± 0.006 | 0.551 ± 0.003 |
| DiffusionV plain | 0.849 | 0.549 | 0.767 | 0.550 |
| DiffusionV hybrid | 0.833 ± 0.003 | 0.547 ± 0.002 | 0.736 ± 0.004 | 0.554 ± 0.004 |

## hybrid minus plain; negative = hybrid better [95% trial-bootstrap CI]

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | -0.0313 [-0.0416, -0.0214] | -0.0022 [-0.0051, +0.0009] | -0.0362 [-0.0481, -0.0247] | -0.0121 [-0.0160, -0.0081] |
| Flow | -0.0180 [-0.0242, -0.0121] | -0.0005 [-0.0028, +0.0019] | -0.0279 [-0.0358, -0.0208] | +0.0015 [-0.0010, +0.0040] |
| DiffusionV | -0.0166 [-0.0240, -0.0092] | -0.0016 [-0.0043, +0.0010] | -0.0310 [-0.0399, -0.0221] | +0.0044 [+0.0016, +0.0072] |

## hybrid minus LinGauss; negative = hybrid better [95% trial-bootstrap CI]

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | -0.0470 [-0.0529, -0.0411] | -0.0277 [-0.0308, -0.0246] | -0.0309 [-0.0373, -0.0249] | -0.0320 [-0.0356, -0.0282] |
| Flow | -0.0296 [-0.0396, -0.0191] | -0.0317 [-0.0349, -0.0284] | -0.0275 [-0.0374, -0.0177] | -0.0307 [-0.0347, -0.0267] |
| DiffusionV | -0.0328 [-0.0401, -0.0252] | -0.0309 [-0.0337, -0.0280] | -0.0268 [-0.0361, -0.0176] | -0.0279 [-0.0312, -0.0247] |

## Hybrid: state gain (other-state ES minus true-state ES) | observed ES

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.156 \| 0.642 | 0.040 \| 0.709 | 0.127 \| 0.634 | 0.055 \| 0.682 |
| GaussMLP plain, observed | 0.654 | 0.721 | 0.652 | 0.693 |
| Flow | 0.130 \| 0.643 | 0.037 \| 0.706 | 0.113 \| 0.636 | 0.050 \| 0.684 |
| Flow plain, observed | 0.646 | 0.711 | 0.631 | 0.683 |
| DiffusionV | 0.139 \| 0.643 | 0.033 \| 0.708 | 0.114 \| 0.637 | 0.044 \| 0.690 |
| DiffusionV plain, observed | 0.645 | 0.716 | 0.639 | 0.690 |
