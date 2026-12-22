Leak-free checkpoint selection (validation CRPS on observed data only) vs paper's selection (Gaussian KL on half the missing cells = uses ground truth). 5 seeds (0-4); D = mean-MAE, E = std-MAE, KL on missing cells (miss mask).

| model | selection | best step | D miss | E miss | KL miss |
|---|---|---|---|---|---|
| x0 (paper loss) | GT-KL (paper) | 6600 | 0.240 ± 0.028 | 0.150 ± 0.020 | 1.314 ± 0.371 |
| x0 (paper loss) | val-CRPS (leak-free) | 5700 | 0.241 ± 0.021 | 0.160 ± 0.012 | 1.450 ± 0.268 |
| x0 SNR-weighted | GT-KL (paper) | 24000 | 0.172 ± 0.036 | 0.040 ± 0.005 | 0.152 ± 0.057 |
| x0 SNR-weighted | val-CRPS (leak-free) | 23200 | 0.176 ± 0.034 | 0.042 ± 0.007 | 0.161 ± 0.061 |
| v-pred | GT-KL (paper) | 4600 | 0.187 ± 0.050 | 0.044 ± 0.014 | 0.190 ± 0.084 |
| v-pred | val-CRPS (leak-free) | 4400 | 0.188 ± 0.035 | 0.042 ± 0.011 | 0.194 ± 0.075 |
| eps-pred | GT-KL (paper) | 6400 | 0.176 ± 0.045 | 0.072 ± 0.025 | 0.143 ± 0.049 |
| eps-pred | val-CRPS (leak-free) | 6000 | 0.183 ± 0.038 | 0.070 ± 0.011 | 0.151 ± 0.046 |
| GLM | GT-KL (paper) | 1900 | 0.133 ± 0.019 | 0.137 ± 0.021 | 0.158 ± 0.020 |
| GLM | val-CRPS (leak-free) | 5500 | 0.231 ± 0.094 | 0.130 ± 0.020 | 0.266 ± 0.137 |
