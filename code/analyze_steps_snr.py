"""Sampling-steps sweep incl. the SNR-weighted x0 model (synthetic benchmark, main setting, 5 seeds, no retraining per step count)."""
import json, os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(f"{R}/results/results.jsonl")]; sw = [r for r in rows if r["exp"] == "main" and "steps_sweep" in r]
M = [("Diffusion", "x0 (paper loss)"), ("DiffusionSNR", "x0, SNR-weighted"), ("DiffusionEps", "eps"), ("DiffusionV", "v"), ("Flow", "Flow")]
ks = sorted(int(k) for k in sw[0]["steps_sweep"]); import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3)); out = []
for a, (c, t) in zip(ax, [("mean_mae", "Mean MAE"), ("std_mae", "Std MAE"), ("kl", "Gaussian KL")]):
    for m, lab in M:
        q = [r for r in sw if r["model"] == m]
        if not q: continue
        v = np.array([[r["steps_sweep"][str(k)]["missing"][c] for k in ks] for r in q]); a.errorbar(ks, v.mean(0), v.std(0, ddof=1) if len(q) > 1 else None, marker="o", ms=3, capsize=2, label=f"{lab} (n={len(q)})")
    a.set_xscale("log"); a.set_yscale("log") if c == "kl" else None; a.set_xlabel("DDIM / Euler sampling steps"); a.set_title(f"{t} (missing area)")
ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{R}/figures/fig_steps_snr.png", dpi=150)
out.append("Missing-area Gaussian KL vs sampling steps (mean over 5 seeds)\n"); out.append("| steps | " + " | ".join(l for _, l in M) + " |"); out.append("|---|" + "---|" * len(M))
for i, k in enumerate(ks):
    out.append(f"| {k} | " + " | ".join(f"{np.mean([r['steps_sweep'][str(k)]['missing']['kl'] for r in sw if r['model'] == m]):.3f}" for m, _ in M) + " |")
open(f"{R}/results/steps_snr_table.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
