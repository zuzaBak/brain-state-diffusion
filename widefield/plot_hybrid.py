"""Main widefield result as a figure: plain vs hybrid (linear mean + neural residual) on state ranges not used for any earlier choice.
Reads results/newsplit_*.jsonl (5 seeds per point) and the LinGauss row of results/newsplit_tables.md. Writes figures/fig_hybrid_newsplit.png."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
C = [("mouse1", "low"), ("mouse2", "low"), ("mouse1", "high40"), ("mouse2", "high40")]
M = ["GaussMLP", "Flow", "DiffusionV"]; NAME = {"low": "lowest 25% of states held out", "high40": "highest 40% of states held out"}
PLAIN, HYB, INK, MUTED, GRID = "#f47230", "#257de0", "#191919", "#666666", "#e5e5e5"
lin = next(l for l in open(os.path.join(RES, "newsplit_tables.md")) if l.startswith("| LinGauss"))
lin = [float(x) for x in lin.split("|")[2:6]]
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK})
fig, axs = plt.subplots(2, 2, figsize=(10, 5.4), sharex=True, sharey=True)
for ax, c, l in zip(axs.flat, C, lin):
    rows = [json.loads(x) for x in open(os.path.join(RES, f"newsplit_{c[0]}_{c[1]}.jsonl"))]
    ax.axvline(l, color=MUTED, lw=1.5, ls=(0, (4, 3)), zorder=1, label="LinGauss (linear baseline)")
    for i, m in enumerate(M):
        v = {h: [r["missing_glob"]["es"] for r in rows if r["model"] == m and r["hybrid"] == h] for h in (False, True)}
        assert len(v[False]) == len(v[True]) == 5
        p, h = np.mean(v[False]), np.mean(v[True])
        ax.plot([p, h], [i, i], color="#c3c2b7", lw=2, zorder=2)
        ax.scatter(p, i, s=75, color=PLAIN, marker="o", edgecolor="white", lw=1.5, zorder=3, label="plain" if i == 0 else None)
        ax.scatter(h, i, s=75, color=HYB, marker="D", edgecolor="white", lw=1.5, zorder=3, label="hybrid: linear mean + neural residual" if i == 0 else None)
        for x, o in ((p, h), (h, p)): ax.annotate(f"{x:.3f}", (x, i), xytext=(8 if x > o else -8, 0), textcoords="offset points", ha="left" if x > o else "right", va="center", fontsize=9,
                                                  bbox=dict(fc="white", ec="none", pad=1), zorder=2.5)
    ax.set_title(f"Mouse {c[0][-1]}, {NAME[c[1]]}", fontsize=10.5, loc="left")
    ax.set_yticks(range(3), M); ax.set_ylim(2.5, -0.5); ax.set_xlim(0.66, 0.845); ax.grid(axis="x", color=GRID, lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
for ax in axs[1]: ax.set_xlabel("Energy score on held-out pairings (lower is better)")
H, L = axs[0, 0].get_legend_handles_labels(); fig.legend(H, L, loc="upper center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig(os.path.join(HERE, "figures", "fig_hybrid_newsplit.png"), dpi=170, facecolor="white")
