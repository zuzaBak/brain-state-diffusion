# x0 hybrid with re-selected alpha, held-out ES, 5 seeds

| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| selected alpha | 0.5 | 0.5 | 1 | 0.5 | 0.75 | 0.75 | 0.5 | 0.5 |
| x0 hybrid (re-selected) | 0.880 | 0.791 | 0.819 | 0.817 | 0.790 | 0.723 | 0.552 | 0.564 |

## re-selected x0 hybrid minus x0 plain [95% trial-bootstrap CI]

| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| diff | -0.026 [-0.038, -0.015] | -0.016 [-0.029, -0.004] | -0.070 [-0.084, -0.055] | -0.045 [-0.055, -0.034] | -0.059 [-0.068, -0.049] | -0.049 [-0.059, -0.038] | -0.008 [-0.012, -0.004] | -0.014 [-0.019, -0.010] |

## re-selected x0 hybrid minus GaussMLP hybrid [95% trial-bootstrap CI]

| model | m1 high | m2 high | m1 low | m2 low | m1 high40 | m2 high40 | m1 mid | m2 mid |
|---|---|---|---|---|---|---|---|---|
| diff | +0.060 [+0.053, +0.067] | +0.059 [+0.050, +0.069] | +0.049 [+0.042, +0.056] | +0.030 [+0.024, +0.036] | +0.035 [+0.030, +0.039] | +0.042 [+0.037, +0.047] | +0.001 [-0.002, +0.005] | +0.015 [+0.011, +0.019] |
