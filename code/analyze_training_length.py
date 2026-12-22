"""Training-length analysis from the checkpoint histories saved by paper_fig2.py (hist columns: step, train loss, val loss, checkpoint criterion).
For the Fig. 2 protocol the criterion is the paper's Gaussian KL on a fixed half of the missing cells (every 500 steps) -> a missing-region learning curve."""
import os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = f"{R}/results/paper_fig2_v2"
M = [("Diffusion", "x0 (paper loss)"), ("x0_w_snr", "x0, SNR-weighted"), ("DiffusionEps", "eps"), ("DiffusionV", "v"), ("GLM", "GLM")]
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.5, 4)); rows = ["| model | n | best step (mean) | KL at best step | KL at last checkpoint | last / best |", "|---|---|---|---|---|---|"]
for k, lab in M:
    H = [np.load(f"{P}/{k}_seed{s}.npz") for s in range(20) if os.path.exists(f"{P}/{k}_seed{s}.npz")]
    if not H: continue
    h = np.stack([x["hist"][:, 3] for x in H]); steps = H[0]["hist"][:, 0]
    ax.plot(steps, np.median(h, 0), label=lab); ax.fill_between(steps, np.percentile(h, 25, 0), np.percentile(h, 75, 0), alpha=.15)
    best = h.min(1); last = h[:, -1]
    rows.append(f"| {lab} | {len(H)} | {np.mean([int(x['best_step']) for x in H]):.0f} | {best.mean():.3f} | {last.mean():.3f} | {np.mean(last / best):.1f}x |")
ax.set_yscale("log"); ax.set_ylim(top=30); ax.set_xlabel("training step"); ax.set_ylabel("KL on selection half of missing cells (median, IQR)"); ax.legend(fontsize=8); ax.grid(alpha=.3)
fig.tight_layout(); fig.savefig(f"{R}/figures/fig2_training_length.png", dpi=150)
open(f"{R}/results/fig2_training_length.md", "w").write("\n".join(rows) + "\n"); print("\n".join(rows))
