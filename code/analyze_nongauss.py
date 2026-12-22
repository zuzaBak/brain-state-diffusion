"""Tables + figure for exp_nongauss.py -> results/nongauss_tables.md, figures/fig_nongauss.png"""
import json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = [json.loads(l) for l in open(os.path.join(ROOT, "results", "nongauss.jsonl"))]
M = ["GLM", "GaussMLP", "MDN", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]; S = sorted({r["sep"] for r in R})
v = lambda s, m, reg, met: np.array([r[reg][met] for r in R if r["sep"] == s and r["model"] == m])
with open(os.path.join(ROOT, "results", "nongauss_tables.md"), "w") as f:
    for reg in ("missing", "observed"):
        for met in ("w1", "ks"):
            f.write(f"### {reg} region, {met.upper()} (mean ± std over {len(v(S[0], M[0], reg, met))} seeds)\n\n| model | " + " | ".join(f"sep={s}" for s in S) + " |\n|" + "---|" * (len(S) + 1) + "\n")
            for m in M: f.write(f"| {m} | " + " | ".join(f"{v(s, m, reg, met).mean():.3f} ± {v(s, m, reg, met).std():.3f}" for s in S) + " |\n")
            f.write("\n")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for a, reg in zip(ax, ("observed", "missing")):
    for m in M: a.errorbar(S, [v(s, m, reg, "w1").mean() for s in S], [v(s, m, reg, "w1").std() for s in S], marker="o", ms=4, capsize=2, label="Diffusion (x0)" if m == "Diffusion" else m)
    a.set_title(f"{reg} state-stimulus region"); a.set_xlabel("mode separation"); a.grid(alpha=0.3)
ax[0].set_ylabel("Wasserstein-1 to true distribution"); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "fig_nongauss.png"), dpi=160)

# follow-up figure: training-set size and band width (missing region)
F = [json.loads(l) for l in open(os.path.join(ROOT, "results", "nongauss_followup.jsonl"))]
FM = ["GaussMLP", "MDN", "Flow", "DiffusionV", "DiffusionEps"]
def pick(s, m, n, w):
    src = R if (n == 5000 and w == 0.15) else F
    return np.array([r["missing"]["w1"] for r in src if r["sep"] == s and r["model"] == m and (src is R or (r["ntrain"] == n and r.get("band", 0.15) == w and r["steps"] == 12000))])
fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharey="row")
for i, s in enumerate((0.5, 1.0)):
    for j, (xs, lab, f) in enumerate((([500, 1000, 2500, 5000, 10000], "training points", lambda m, x: pick(s, m, x, 0.15)), ([0.05, 0.15, 0.25, 0.35], "missing band half-width w", lambda m, x: pick(s, m, 5000, x)))):
        a = ax[i, j]
        for m in FM: a.errorbar(xs, [f(m, x).mean() for x in xs], [f(m, x).std() for x in xs], marker="o", ms=4, capsize=2, label=m)
        if j == 0: a.set_xscale("log"); a.set_ylabel(f"missing-region W1 (sep={s})")
        a.set_xlabel(lab); a.grid(alpha=0.3)
ax[0, 0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "fig_nongauss_followup.png"), dpi=160)
