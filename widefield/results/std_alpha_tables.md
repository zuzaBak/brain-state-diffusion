# Standardisation strength (128 PCs, 3 seeds). Missing-pairing energy score, global temperature; lower is better.

## alpha = 0.0

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.896 | 0.551 | 0.780 | 0.560 |
| LowRankGauss | 0.872 | 0.548 | 0.803 | 0.558 |
| Flow | 0.862 | 0.579 | 0.757 | 0.570 |
| Diffusion | 0.943 | 0.579 | 0.837 | 0.590 |
| DiffusionV | 0.925 | 0.590 | 0.832 | 0.594 |
| DiffusionEps | 0.936 | 0.702 | 0.850 | 0.728 |
| DiffusionSNR | 0.923 | 0.585 | 0.819 | 0.614 |

## alpha = 0.25

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.879 | 0.549 | 0.769 | 0.559 |
| LowRankGauss | 0.873 | 0.548 | 0.784 | 0.560 |
| Flow | 0.863 | 0.569 | 0.777 | 0.568 |
| Diffusion | 0.904 | 0.559 | 0.801 | 0.576 |
| DiffusionV | 0.910 | 0.579 | 0.824 | 0.585 |
| DiffusionEps | 0.942 | 0.691 | 0.834 | 0.709 |
| DiffusionSNR | 0.923 | 0.587 | 0.819 | 0.616 |

## alpha = 0.5

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.865 | 0.550 | 0.772 | 0.565 |
| LowRankGauss | 0.889 | 0.550 | 0.783 | 0.564 |
| Flow | 0.874 | 0.547 | 0.768 | 0.551 |
| Diffusion | 0.915 | 0.570 | 0.809 | 0.590 |
| DiffusionV | 0.872 | 0.549 | 0.781 | 0.556 |
| DiffusionEps | 0.925 | 0.678 | 0.832 | 0.706 |
| DiffusionSNR | 0.923 | 0.594 | 0.823 | 0.621 |

## alpha = 0.75

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.877 | 0.557 | 0.759 | 0.572 |
| LowRankGauss | 0.898 | 0.572 | 0.794 | 0.576 |
| Flow | 0.855 | 0.554 | 0.759 | 0.547 |
| Diffusion | 0.914 | 0.567 | 0.811 | 0.578 |
| DiffusionV | 0.856 | 0.545 | 0.761 | 0.550 |
| DiffusionEps | 0.923 | 0.685 | 0.962 | 0.722 |
| DiffusionSNR | 0.914 | 0.587 | 0.829 | 0.623 |

## alpha = 1.0

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.854 | 0.554 | 0.756 | 0.563 |
| LowRankGauss | 0.883 | 0.553 | 0.771 | 0.574 |
| Flow | 0.869 | 0.556 | 0.760 | 0.564 |
| Diffusion | 0.890 | 0.572 | 0.788 | 0.589 |
| DiffusionV | 0.883 | 0.565 | 0.765 | 0.578 |
| DiffusionEps | 1.000 | 0.900 | 1.327 | 1.081 |
| DiffusionSNR | 0.940 | 0.596 | 0.875 | 0.635 |

## alpha selected on validation ES: held-out ES (selected alpha)

| model | mouse1 high | mouse1 mid | mouse2 high | mouse2 mid |
|---|---|---|---|---|
| GaussMLP | 0.854 (1.0) | 0.554 (1.0) | 0.772 (0.5) | 0.563 (1.0) |
| LowRankGauss | 0.872 (0.0) | 0.553 (1.0) | 0.784 (0.25) | 0.558 (0.0) |
| Flow | 0.855 (0.75) | 0.554 (0.75) | 0.759 (0.75) | 0.547 (0.75) |
| Diffusion | 0.904 (0.25) | 0.559 (0.25) | 0.801 (0.25) | 0.578 (0.75) |
| DiffusionV | 0.856 (0.75) | 0.545 (0.75) | 0.761 (0.75) | 0.550 (0.75) |
| DiffusionEps | 0.942 (0.25) | 0.678 (0.5) | 0.834 (0.25) | 0.706 (0.5) |
| DiffusionSNR | 0.923 (0.0) | 0.585 (0.0) | 0.819 (0.0) | 0.614 (0.0) |
