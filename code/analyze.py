"""Make tables + figures from results/results.jsonl and results/npz/*.npz"""
import json, os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RES, FIG = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
sys.path.insert(0, HERE)
from common import mu_fn, sigma_fn, oracle_samples, eval_points, score_samples

rows = [json.loads(l) for l in open(os.path.join(RES, "results.jsonl"))]
MODELS = ["GLM", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
SW = ("Diffusion", "DiffusionV", "DiffusionEps", "Flow")
COL = {"GLM": "#7f7f7f", "GaussMLP": "#2a9d8f", "Flow": "#e9a03b", "Diffusion": "#6b4fbb", "DiffusionV": "#c2185b", "DiffusionEps": "#1565c0", "Oracle": "#222222"}
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "figure.dpi": 130})

def flat(r):
    d = {k: r[k] for k in ("exp", "model", "seed", "kind", "w", "u_max", "n_train", "best_step", "train_time")}
    for reg in ("missing", "observed"):
        for m, v in r.get(reg, {}).items(): d[f"{reg}_{m}"] = v
    return d
df = pd.DataFrame([flat(r) for r in rows])
df.to_csv(os.path.join(RES, "all_results.csv"), index=False)

def agg(sub, by, cols):
    g = sub.groupby(by)[cols].agg(["mean", "std", "count"])
    return g

def oracle_floor(kind, w, u_max):
    pts = eval_points(kind, w, u_max)
    return {reg: score_samples(pts[reg], oracle_samples(pts[reg], 64)) for reg in pts if pts[reg] is not None}

def lineplot(ax, sub, x, metric, models=MODELS, logy=False):
    for m in models:
        s = sub[sub.model == m].groupby(x)[metric].agg(["mean", "std"]).reset_index()
        if s.empty: continue
        ax.errorbar(s[x], s["mean"], yerr=s["std"].fillna(0), marker="o", ms=4, capsize=2, color=COL[m], label=m)
    if logy: ax.set_yscale("log")

out = open(os.path.join(RES, "tables.md"), "w")
def emit(s=""): print(s); out.write(s + "\n")

# ---------------- E1/E2 main table ----------------
main = df[df.exp == "main"]
if len(main):
    emit("## Main (band w=0.15, n=5000, 5 seeds): mean ± std across seeds\n")
    emit("| model | miss mean-MAE | miss std-MAE | miss KL | obs mean-MAE | obs std-MAE | obs KL |\n|---|---|---|---|---|---|---|")
    fl = oracle_floor("band", 0.15, 0.7)
    for m in MODELS:
        s = main[main.model == m]
        if s.empty: continue
        f = lambda c: f"{s[c].mean():.3f} ± {s[c].std():.3f}"
        emit(f"| {m} (n={len(s)}) | {f('missing_mean_mae')} | {f('missing_std_mae')} | {f('missing_kl')} | {f('observed_mean_mae')} | {f('observed_std_mae')} | {f('observed_kl')} |")
    emit(f"| Oracle floor (K=64) | {fl['missing']['mean_mae']:.3f} | {fl['missing']['std_mae']:.3f} | {fl['missing']['kl']:.3f} | {fl['observed']['mean_mae']:.3f} | {fl['observed']['std_mae']:.3f} | {fl['observed']['kl']:.3f} |")
    ng = df[df.exp == "nogap"]
    for m in MODELS:
        s = ng[ng.model == m]
        if len(s): emit(f"| {m} trained WITHOUT gap (n={len(s)}) | {s.missing_mean_mae.mean():.3f} | {s.missing_std_mae.mean():.3f} | {s.missing_kl.mean():.3f} | - | - | - |")
    emit()
    # Fig: MAE bars, paper Fig 2D/E style
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, (c, t) in zip(ax, [("mean_mae", "Mean MAE"), ("std_mae", "Std MAE"), ("kl", "Gaussian KL")]):
        w = 0.8 / len(MODELS)
        for i, m in enumerate(MODELS):
            s = main[main.model == m]
            for j, reg in enumerate(("observed", "missing")):
                v = s[f"{reg}_{c}"]
                a.bar(j + (i - (len(MODELS) - 1) / 2) * w, v.mean(), w, yerr=v.std(), color=COL[m], alpha=1 if reg == "missing" else .55,
                      label=m if j == 0 else None, capsize=2)
        for j, reg in enumerate(("observed", "missing")):
            a.plot([j - .4, j + .4], [fl[reg][c]] * 2, "k--", lw=1, label="oracle floor (K=64)" if j == 0 else None)
        a.set_xticks([0, 1]); a.set_xticklabels(["observed area", "missing area"]); a.set_title(t)
        if c == "kl": a.set_yscale("log")
    ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_main_mae.png")); plt.close(fig)

    # Fig: surfaces (seed 0)
    g = (np.arange(30) + .5) / 30; gs, gu = np.meshgrid(g, g, indexing="ij")
    fig, ax = plt.subplots(2, 1 + len(MODELS), figsize=(2.9 * (1 + len(MODELS)), 5.4))
    truth = {"mean": mu_fn(gs, gu), "std": sigma_fn(gs, gu)}
    names = ["Truth"] + MODELS
    for r, q in enumerate(("mean", "std")):
        vmin, vmax = (-2.5, 2.5) if q == "mean" else (0.05, 0.9)
        for c, nm in enumerate(names):
            if nm == "Truth": z = truth[q]
            else:
                p = os.path.join(RES, "npz", f"expmain_model{nm}_seed0_kindband_w0.15_u_max0.7_n_train5000_train_kindband.npz")
                if not os.path.exists(p): ax[r, c].axis("off"); continue
                z = np.load(p)[f"grid_{q}"]
            im = ax[r, c].imshow(z.T, origin="lower", extent=[0, 1, 0, 1], vmin=vmin, vmax=vmax, cmap="viridis" if r == 0 else "magma")
            ax[r, c].plot([0, .85], [.15, 1], "w--", lw=.8); ax[r, c].plot([.15, 1], [0, .85], "w--", lw=.8)
            ax[r, c].set_title(f"{nm} ({q})", fontsize=9); ax[r, c].set_xlabel("state s"); ax[r, c].set_ylabel("stimulus u")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_surfaces.png")); plt.close(fig)

    # Fig: sampling steps sweep
    sw = [r for r in rows if r["exp"] == "main" and "steps_sweep" in r]
    if sw:
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
        for a, (c, t) in zip(ax, [("mean_mae", "Mean MAE"), ("std_mae", "Std MAE"), ("kl", "Gaussian KL")]):
            for m in SW:
                ks = sorted(int(k) for k in sw[0]["steps_sweep"])
                M = np.array([[r["steps_sweep"][str(k)]["missing"][c] for k in ks] for r in sw if r["model"] == m])
                a.errorbar(ks, M.mean(0), M.std(0), marker="o", ms=4, capsize=2, color=COL[m], label=m)
            a.set_xscale("log"); a.set_xlabel("sampling steps"); a.set_title(f"{t} (missing area)")
            if c == "kl": a.set_yscale("log")
            for m in ("GaussMLP", "GLM"):                     # one-shot reference lines
                a.axhline(main[main.model == m][f"missing_{c}"].mean(), color=COL[m], ls=":", label=f"{m} (no steps)")
        ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_steps.png")); plt.close(fig)
        emit("## Sampling-step sweep, missing area (mean over seeds)\n")
        emit("| steps | " + " | ".join(f"{m} {c}" for m in SW for c in ("mean_mae", "std_mae", "kl")) + " |\n|" + "---|" * (1 + 3 * len(SW)))
        for k in sorted(int(k) for k in sw[0]["steps_sweep"]):
            cells = [f"{np.mean([r['steps_sweep'][str(k)]['missing'][c] for r in sw if r['model'] == m]):.3f}" for m in SW for c in ("mean_mae", "std_mae", "kl")]
            emit(f"| {k} | " + " | ".join(cells) + " |")
        emit()

    # Fig: learning curves
    fig, ax = plt.subplots(1, 4, figsize=(14, 3))
    for a, m in zip(ax, ("GaussMLP", "Flow", "Diffusion", "DiffusionV")):
        p = os.path.join(RES, "npz", f"expmain_model{m}_seed0_kindband_w0.15_u_max0.7_n_train5000_train_kindband.npz")
        if os.path.exists(p):
            h = np.load(p)["hist"]; a.plot(h[:, 0], h[:, 1], label="train loss (batch)", color="C0", alpha=.5)
            a.plot(h[:, 0], h[:, 2], label="val loss (observed)", color="C1")
            a2 = a.twinx(); a2.plot(h[:, 0], h[:, 3], color="C3", label="val CRPS (ckpt criterion)"); a2.set_ylabel("val CRPS")
            a.axvline(float(df[(df.exp == "main") & (df.model == m) & (df.seed == 0)].best_step.iloc[0]), color="k", ls="--", lw=.8)
        a.set_title(m); a.set_xlabel("step")
    ax[0].legend(fontsize=7, frameon=False); fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_curves.png")); plt.close(fig)

# ---------------- ablations ----------------
def ablation(exp, x, xlabel, fname, base=None, title=""):
    sub = df[df.exp == exp]
    if base is not None: sub = pd.concat([sub, base])
    if sub.empty: return
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
    for a, (c, t) in zip(ax, [("mean_mae", "Mean MAE"), ("std_mae", "Std MAE"), ("kl", "Gaussian KL")]):
        lineplot(a, sub, x, f"missing_{c}", logy=(c == "kl")); a.set_xlabel(xlabel); a.set_title(f"{t} (missing area)")
    ax[0].legend(fontsize=7, frameon=False); fig.suptitle(title, fontsize=9); fig.tight_layout(); fig.savefig(os.path.join(FIG, fname)); plt.close(fig)
    emit(f"## {exp}: missing-area metrics (mean over seeds), by {x}\n")
    emit(f"| {x} | model | mean-MAE | std-MAE | KL | n |\n|---|---|---|---|---|---|")
    for xv, m in [(a, b) for a in sorted(sub[x].unique()) for b in MODELS]:
        s = sub[(sub[x] == xv) & (sub.model == m)]
        if len(s): emit(f"| {xv} | {m} | {s.missing_mean_mae.mean():.3f} | {s.missing_std_mae.mean():.3f} | {s.missing_kl.mean():.3f} | {len(s)} |")
    emit()

b = main[main.seed < 3] if len(main) else None
ablation("band", "w", "missing-band half-width w", "fig_band.png", base=b.assign(exp="band") if b is not None else None, title="Width of missing region (n=5000)")
n5 = main[main.seed < 3] if len(main) else None
ablation("ntrain", "n_train", "training-set size", "fig_ntrain.png", base=n5.assign(exp="ntrain") if n5 is not None else None, title="Training-set size (w=0.15)")

# ---------------- OOD failure case ----------------
ood = df[df.exp == "ood"]
if len(ood):
    ablation("ood", "u_max", "training stimulus range u ≤ u_max", "fig_ood_summary.png", title="Extrapolation: stimulus u > u_max never seen")
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for a, um in zip(ax, (0.5, 0.7, 0.85)):
        for m in MODELS:
            xs, ys = [], []
            for sd in range(3):
                p = os.path.join(RES, "npz", f"expood_model{m}_seed{sd}_kindood_w0.15_u_max{um}_n_train5000_train_kindood.npz")
                if not os.path.exists(p): continue
                z = np.load(p); pts = z["missing_pts"]; e = np.abs(z["missing_mean"] - mu_fn(pts[:, 0], pts[:, 1]))
                bins = np.linspace(um, 1, 6); idx = np.digitize(pts[:, 1], bins) - 1
                ys.append([e[idx == i].mean() for i in range(5)]); xs = (bins[:-1] + bins[1:]) / 2
            if ys: a.errorbar(xs, np.mean(ys, 0), np.std(ys, 0), marker="o", ms=3, capsize=2, color=COL[m], label=m)
        a.axvline(um, color="k", ls="--", lw=.8); a.set_title(f"trained on u ≤ {um}"); a.set_xlabel("stimulus u (missing region)")
    ax[0].set_ylabel("mean |error| of predicted mean"); ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ood_distance.png")); plt.close(fig)
    # OOD surfaces
    fig, ax = plt.subplots(1, 1 + len(MODELS), figsize=(2.9 * (1 + len(MODELS)), 2.9)); g = (np.arange(30) + .5) / 30; gs, gu = np.meshgrid(g, g, indexing="ij")
    ax[0].imshow(mu_fn(gs, gu).T, origin="lower", extent=[0, 1, 0, 1], vmin=-2.5, vmax=2.5); ax[0].set_title("Truth (mean)")
    for a, m in zip(ax[1:], MODELS):
        p = os.path.join(RES, "npz", f"expood_model{m}_seed0_kindood_w0.15_u_max0.7_n_train5000_train_kindood.npz")
        if os.path.exists(p): a.imshow(np.load(p)["grid_mean"].T, origin="lower", extent=[0, 1, 0, 1], vmin=-2.5, vmax=2.5)
        a.set_title(f"{m} (train u≤0.7)")
    for a in ax: a.axhline(.7, color="w", ls="--", lw=.8); a.set_xlabel("state s"); a.set_ylabel("stimulus u")
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_ood_surfaces.png")); plt.close(fig)
out.close()
