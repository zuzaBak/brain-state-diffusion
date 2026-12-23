"""Redraws the report figures from the saved results of the repository.
Usage: python make_figures.py /path/to/brain-state-diffusion /path/to/output_folder"""
import csv, json, os, re, shutil, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

REPO, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "pdf.fonttype": 42, "axes.linewidth": 0.6, "lines.linewidth": 1.2})
C = {"GLM": "#777777", "GaussMLP": "#1b8a7a", "MDN": "#111111", "Flow": "#d98200", "Diffusion": "#6b4fbb",
     "DiffusionV": "#c2185b", "DiffusionEps": "#1565c0"}
K = {"GLM": "s", "GaussMLP": "^", "MDN": "*", "Flow": "o", "Diffusion": "X", "DiffusionV": "D", "DiffusionEps": "v"}
N = {"Diffusion": "x0 (paper loss)", "DiffusionV": "v-pred.", "DiffusionEps": "eps-pred."}
lab = lambda m: N.get(m, m)
save = lambda f, n: (f.savefig(os.path.join(OUT, n + ".pdf")), f.savefig(os.path.join(OUT, "_" + n + ".png"), dpi=200), plt.close(f))

# 1. surfaces: panels cut from the repository's fig_surfaces.png (the underlying .npz files are not in the repository)
im = np.asarray(Image.open(os.path.join(REPO, "figures", "fig_surfaces.png")).convert("RGB"))
dx, x0, w, h = 374.0, 99, 243, 243
cols = {"Truth": 0, "GLM": 1, "Diffusion": 4, "DiffusionV": 5}
f, ax = plt.subplots(2, 4, figsize=(3.45, 1.95), sharex=True, sharey=True, layout="constrained")
for r, (y0, q) in enumerate(((43, "Mean"), (384, "Std. dev."))):
    for c, (m, i) in enumerate(cols.items()):
        a = ax[r, c]; xs = int(round(x0 + dx * i))
        a.imshow(im[y0 + 1:y0 + h - 2, xs + 2:xs + w - 1], extent=[0, 1, 0, 1], aspect="equal")
        a.plot([0, .85], [.15, 1], "w--", lw=.8); a.plot([.15, 1], [0, .85], "w--", lw=.8); a.set_xlim(0, 1); a.set_ylim(0, 1)
        a.set_xticks([0, 1]); a.set_yticks([0, 1])
        for s in a.spines.values(): s.set_visible(False)
        if r == 0: a.set_title("Truth" if m == "Truth" else {"GLM": "GLM", "Diffusion": "x0", "DiffusionV": "v-pred."}[m])
        if c == 0: a.set_ylabel(q + "\nstimulus $u$")
        if r == 1: a.set_xlabel("state $s$", labelpad=-4)
    sm = plt.cm.ScalarMappable(plt.Normalize(*((-2.5, 2.5) if r == 0 else (0.05, 0.9))), "viridis" if r == 0 else "magma")
    cb = f.colorbar(sm, ax=ax[r], shrink=0.85, aspect=12, pad=0.02, ticks=[-2, 0, 2] if r == 0 else [0.2, 0.5, 0.8]); cb.outline.set_visible(False)
save(f, "fig_surfaces")

# 2. main synthetic benchmark
R = [r for r in csv.DictReader(open(os.path.join(REPO, "results", "all_results.csv"))) if r["exp"] == "main"]
M = ["GLM", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
f, ax = plt.subplots(1, 3, figsize=(7.1, 1.75), layout="constrained", sharey=True)
for a, (k, t) in zip(ax, (("mean_mae", "Error of predicted mean (MAE)"), ("std_mae", "Error of predicted std. dev. (MAE)"), ("kl", "Gaussian KL (log scale)"))):
    for i, m in enumerate(M):
        for reg, d, fill in (("observed", -0.17, "white"), ("missing", 0.17, C[m])):
            v = np.array([float(r[f"{reg}_{k}"]) for r in R if r["model"] == m]); assert len(v) == 5
            a.errorbar(v.mean(), i + d, xerr=v.std(ddof=1), fmt="o", ms=5, mfc=fill, mec=C[m], ecolor=C[m], capsize=2, elinewidth=1)
    if k == "kl": a.set_xscale("log"); a.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2], ["0.05", "0.1", "0.2", "0.5", "1", "2"]); a.minorticks_off()
    else: a.set_xlim(0)
    a.set_yticks(range(6), [lab(m) for m in M]); a.set_ylim(5.5, -0.5); a.set_xlabel(t); a.grid(axis="x", color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
hd = [plt.Line2D([], [], ls="", marker="o", ms=5, mfc=c, mec="#444444") for c in ("white", "#444444")]
f.legend(hd, ["observed pairings", "missing pairings"], loc="outside upper center", ncols=2)
save(f, "fig_main")

# 3. hybrid on state ranges not used for earlier choices
W = os.path.join(REPO, "widefield", "results")
cond = [("mouse1", "low"), ("mouse2", "low"), ("mouse1", "high40"), ("mouse2", "high40")]
lin = [float(x) for x in next(l for l in open(os.path.join(W, "newsplit_tables.md")) if l.startswith("| LinGauss")).split("|")[2:6]]
f, ax = plt.subplots(1, 4, figsize=(7.1, 1.75), layout="constrained", sharey=True)
for a, (mo, kd), l in zip(ax, cond, lin):
    rows = [json.loads(x) for x in open(os.path.join(W, f"newsplit_{mo}_{kd}.jsonl"))]
    a.axvline(l, color="#666666", lw=1.2, ls=(0, (4, 3)))
    for i, m in enumerate(("GaussMLP", "Flow", "DiffusionV")):
        p, h = (np.array([r["missing_glob"]["es"] for r in rows if r["model"] == m and r["hybrid"] is b]) for b in (False, True))
        assert len(p) == len(h) == 5
        a.plot([p.mean(), h.mean()], [i, i], color="#c3c2b7", lw=2, zorder=2)
        for v, c, k in ((p, "#e0621f", "o"), (h, "#1f6fd0", "D")):
            a.plot(v, np.full(5, i) + 0.24 + np.linspace(-.05, .05, 5), ls="", marker=k, ms=1.8, color=c, alpha=0.6, mec="none")
            a.plot(v.mean(), i, ls="", marker=k, ms=6, color=c, mec="white", mew=0.6, zorder=3)
    a.set_title(f"Mouse {mo[-1]}, " + ("low split" if kd == "low" else "high40 split"))
    a.set_yticks(range(3), ["GaussMLP", "Flow", "v-pred."]); a.set_ylim(2.6, -0.5); a.grid(axis="x", color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
    c0 = round(l, 2); a.set_xlim(l - 0.05, l + 0.055); a.xaxis.set_major_locator(plt.MultipleLocator(0.02))
f.supxlabel("Energy score on held-out pairings (lower is better)", fontsize=7.5)
hd = [plt.Line2D([], [], ls="", marker="o", ms=6, color="#e0621f"), plt.Line2D([], [], ls="", marker="D", ms=6, color="#1f6fd0"), plt.Line2D([], [], color="#666666", ls=(0, (4, 3)))]
f.legend(hd, ["plain neural model", "hybrid (linear mean + neural residual)", "LinGauss alone"], loc="outside upper center", ncols=3)
save(f, "fig_hybrid")

# 4. bimodal responses, missing region
R = [json.loads(l) for l in open(os.path.join(REPO, "results", "nongauss.jsonl"))]; S = sorted({r["sep"] for r in R})
f, a = plt.subplots(figsize=(3.45, 2.35), layout="constrained")
for m in ("GLM", "Diffusion", "GaussMLP", "Flow", "DiffusionV", "DiffusionEps", "MDN"):
    v = np.array([[r["missing"]["w1"] for r in R if r["sep"] == s and r["model"] == m] for s in S]); assert v.shape[1] == 5
    a.errorbar(S, v.mean(1), v.std(1, ddof=1), color=C[m], marker=K[m], ms=6 if m == "MDN" else 4, capsize=1.5, elinewidth=0.7, label=lab(m))
a.set_xticks(S); a.set_ylim(0); a.set_xlabel("mode separation of the true response"); a.set_ylabel("W1 distance, missing pairings"); a.grid(color="#eeeeee", lw=0.6)
f.legend(loc="outside right center", handlelength=1.4)
save(f, "fig_nongauss")

# 5. data fraction: hybrid minus plain with trial-bootstrap intervals (from extra_tables.md)
txt = open(os.path.join(W, "extra_tables.md")).read().split("# Training fraction")[1].split("## hybrid minus plain")[1].split("## ")[0]
f, ax = plt.subplots(1, 2, figsize=(3.45, 1.85), layout="constrained", sharey=True)
for m, d in (("GaussMLP", -0.16), ("Flow", 0), ("DiffusionV", 0.16)):
    t = np.array([[float(z) for z in re.findall(r"[+-]\d\.\d+", cell)] for cell in next(l for l in txt.splitlines() if l.startswith(f"| {m} |")).split("|")[2:10]])
    for j, a in enumerate(ax):
        e = t[4 * j:4 * j + 4]
        a.errorbar(np.arange(4) + d, e[:, 0], [e[:, 0] - e[:, 1], e[:, 2] - e[:, 0]], fmt=K[m], ms=3.8, color=C[m], capsize=1.5, elinewidth=0.9, label=lab(m) if j == 0 else None)
for j, a in enumerate(ax):
    a.axhline(0, color="#444444", lw=0.8, ls=(0, (4, 3))); a.set_xticks(range(4), ["10%", "25%", "50%", "100%"]); a.set_title(f"Mouse {j + 1}"); a.set_xlim(-0.5, 3.5)
ax[0].set_ylabel("hybrid $-$ plain\n(energy score)"); f.supxlabel("training trials used", fontsize=7.5); f.legend(loc="outside upper center", ncols=3, handletextpad=0.2)
save(f, "fig_datafrac")

# 6. controls for the loss-weighting result (missing-region KL)
RS = os.path.join(REPO, "results")
cells = lambda l: [c.strip() for c in l.strip().strip("|").split("|")]
abl = {cells(l)[0].split(" (n")[0]: cells(l) for l in open(os.path.join(RS, "paper_fig2_ablation_table.md")) if "(n=5)" in l}
SN = "#8a5a00"
f, ax = plt.subplots(1, 3, figsize=(7.1, 1.95), layout="constrained", width_ratios=[1.25, 1, 1.1])
rows = [("x0, weight 1 (paper)", "Diffusion", "x0_linsched", C["Diffusion"]), ("x0, Min-SNR-5", "x0_w_minsnr5", None, SN), ("x0, weight SNR", "x0_w_snr", None, SN),
        ("x0, weight 1+SNR", "x0_w_snr1", None, SN), ("eps-prediction", "DiffusionEps", "Eps_linsched", C["DiffusionEps"]), ("v-prediction", "DiffusionV", "V_linsched", C["DiffusionV"])]
for i, (n, a, b, c) in enumerate(rows):
    ax[0].plot(float(abl[a][5]), i, "o", ms=5, color=c)
    if b: ax[0].plot(float(abl[b][5]), i, "o", ms=5, mfc="white", mec=c, zorder=1)
ax[0].set_yticks(range(6), [r[0] for r in rows]); ax[0].set_ylim(5.5, -0.5); ax[0].set_xscale("log"); ax[0].set_xlim(0.1, 3); ax[0].set_xlabel("KL, missing pairings")
ax[0].set_xticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"]); ax[0].set_title("a  Loss weighting and schedule", loc="left")
ax[0].legend([plt.Line2D([], [], ls="", marker="o", ms=5, mfc=c, mec="#444444") for c in ("#444444", "white")], ["cosine", "linear"], loc="lower right", handletextpad=0.1)
cap = {}
for l in open(os.path.join(RS, "fig2_seeds10_capacity.md")):
    if ", width " in l: n, w = cells(l)[0].rsplit(", width ", 1); cap.setdefault(n, []).append((int(w), float(cells(l)[-1].split()[0])))
for n, c, k in (("x0 (paper loss)", C["Diffusion"], "X"), ("x0, SNR-weighted", SN, "P"), ("v", C["DiffusionV"], "D")): ax[1].plot(*zip(*cap[n]), color=c, marker=k, ms=4.5)
ax[1].set_xscale("log", base=2); ax[1].set_xticks([32, 64, 128, 256], ["32", "64", "128", "256"]); ax[1].set_xlabel("network width"); ax[1].set_title("b  Capacity", loc="left")
st = np.array([[float(x) for x in cells(l)] for l in open(os.path.join(RS, "steps_snr_table.md")) if re.match(r"\| \d", l)]); st = st[st[:, 0] >= 5]
for j, (n, c, k) in enumerate((("x0 (paper loss)", C["Diffusion"], "X"), ("x0, SNR-weighted", SN, "P"), ("eps-pred.", C["DiffusionEps"], "v"), ("v-pred.", C["DiffusionV"], "D"), ("Flow", C["Flow"], "o"))): ax[2].plot(st[:, 0], st[:, j + 1], color=c, marker=k, ms=4.5, label=n)
ax[2].set_xscale("log"); ax[2].set_xticks([5, 10, 20, 50, 200], ["5", "10", "20", "50", "200"]); ax[2].set_xlabel("sampling steps"); ax[2].set_title("c  Sampling cost", loc="left")
for a in ax: a.minorticks_off(); a.grid(color="#eeeeee", lw=0.6); a.set_axisbelow(True)
for a in ax[1:]: a.set_yscale("log"); a.set_ylim(0.1, 3); a.set_yticks([0.1, 0.2, 0.5, 1, 2], ["0.1", "0.2", "0.5", "1", "2"]); a.minorticks_off()
ax[1].set_ylabel("KL, missing pairings"); f.legend(loc="outside right center", handlelength=1.6)
save(f, "fig_controls")

# 7. stimulus extrapolation (failure case), 3 seeds
R = [r for r in csv.DictReader(open(os.path.join(REPO, "results", "all_results.csv"))) if r["exp"] == "ood"]; U = [0.5, 0.7, 0.85]
f, ax = plt.subplots(1, 3, figsize=(7.1, 1.85), layout="constrained")
for a, (k, t) in zip(ax, (("mean_mae", "error of the mean (MAE)"), ("std_mae", "error of the std. dev. (MAE)"), ("kl", "Gaussian KL (log scale)"))):
    for j, m in enumerate(M):
        v = np.array([[float(r[f"missing_{k}"]) for r in R if r["model"] == m and float(r["u_max"]) == u] for u in U]); assert v.shape == (3, 3)
        a.errorbar(np.array(U) + (j - 2.5) * 0.004, v.mean(1), v.std(1, ddof=1), color=C[m], marker=K[m], ms=4, capsize=1.5, elinewidth=0.7, label=lab(m) if k == "kl" else None)
    a.set_xticks(U); a.set_xlabel(r"training range $u \leq u_{\max}$"); a.set_ylabel(t); a.grid(color="#eeeeee", lw=0.6); a.set_axisbelow(True)
    if k == "kl": a.set_yscale("log"); a.set_yticks([0.5, 1, 2, 5, 10], ["0.5", "1", "2", "5", "10"]); a.minorticks_off()
    else: a.set_ylim(0)
f.legend(loc="outside right center", handlelength=1.4)
save(f, "fig_ood")

# 8. learning curves: the curves are cut from the repository's fig2_training_length.png and get larger labels
im = np.asarray(Image.open(os.path.join(REPO, "figures", "fig2_training_length.png")).convert("RGB")).copy()
L, Rr, T, Bm = 117, 951, 24, 510                       # inside of the axes, pixels
im[28:166, 730:948] = 255                               # the small legend is redrawn below
px = lambda x: (x - 142) / (914 - 142) * 30000
ly = lambda y: 1 - (y - 101) / (428 - 101) * 2          # log10 of the KL
f, a = plt.subplots(figsize=(3.45, 2.2), layout="constrained")
a.imshow(im[T:Bm, L:Rr], extent=[px(L), px(Rr), ly(Bm), ly(T)], aspect="auto", interpolation="lanczos")
a.set_xticks([0, 10000, 20000, 30000], ["0", "10k", "20k", "30k"]); a.set_yticks([-1, 0, 1], ["0.1", "1", "10"]); a.set_xlabel("training step"); a.set_ylabel("KL, selection cells")
a.set_xlim(px(L), px(Rr)); a.set_ylim(ly(Bm), ly(T))
f.legend([plt.Line2D([], [], color=c, lw=1.6) for c in ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd")], ["x0 (paper loss)", "x0, SNR-weighted", "eps-pred.", "v-pred.", "GLM"], loc="outside upper center", ncols=3, handlelength=1.3, columnspacing=1)
save(f, "fig_curves")

# 9. replication of the paper's Figure 2, panels A-C: maps cut from the repository's fig2_replication_v2.png, with larger labels
im = np.asarray(Image.open(os.path.join(REPO, "figures", "fig2_replication_v2.png")).convert("RGB"))
f, ax = plt.subplots(1, 5, figsize=(7.1, 1.75), layout="constrained", sharey=True)
for a, (t, x0, x1, y0, y1) in zip(ax, (("a  Training pairings", 93, 384, 124, 415), ("b  Mean, x0 model", 546, 755, 165, 374), ("    Mean, truth", 876, 1066, 175, 364), ("c  Std. dev., x0 model", 1206, 1415, 165, 374), ("    Std. dev., truth", 1536, 1726, 175, 364))):
    a.imshow(im[y0:y1, x0:x1], extent=[0, 1, 0, 1], interpolation="nearest"); a.set_title(t, loc="left", fontsize=7.5); a.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); a.set_yticks([0, 0.5, 1], ["0", "0.5", "1"]); a.set_xlabel("stimulus")
ax[0].set_ylabel("state")
for i, (lo, hi, cm, tk) in ((2, (-2.5, 3.5, "viridis", [-2, 0, 2])), (4, (0.1, 0.9, "magma", [0.2, 0.5, 0.8]))):
    cb = f.colorbar(plt.cm.ScalarMappable(plt.Normalize(lo, hi), cm), ax=ax[i], shrink=0.75, aspect=12, pad=0.03, ticks=tk); cb.outline.set_visible(False)
save(f, "fig_replication")
