"""Replicate Figure 2 of Sheng et al. (NeurIPS 2026) with the protocol of Appendix A, as literally as the text allows.
Protocol (A.1-A.6): 5000 train / 1000 val points outside M={|s-u|<=0.15}; 10x10 analysis grid (cell missing iff its centre is in M -> 72 obs / 28 missing);
Diffusion: 4x128 SiLU MLP, x0-pred, cosine schedule T=1000, DDIM-50, AdamW bs128 wd1e-4 clip 1, lr 1e-3->1e-5 cosine, EMA .999, **30,000 steps**;
GLM: 16 raised-cosine basis, softplus link, homoscedastic variance, Adam 1e-3, **15,000 steps**;
checkpoint = lowest Gaussian KL (vs ground truth) on a fixed random half (14/28) of the missing cells, 200 samples/cell, evaluated every 500 steps;
reporting: 200 samples in every 10x10 cell (drawn at uniform locations inside the cell), per-cell |mu_hat-mu|, |sigma_hat-sigma| vs truth at the CELL CENTRE,
mean +- s.e.m. across cells; heatmaps from a 50x50 fine grid with 200 samples/cell.
Usage: python paper_fig2.py run [--seeds 5] | python paper_fig2.py plot"""
import os, sys, json, argparse, numpy as np, multiprocessing as mp
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
OUT = os.path.join(ROOT, "results", "paper_fig2_v2"); FIG = os.path.join(ROOT, "figures"); os.makedirs(OUT, exist_ok=True)
W, G, K = 0.15, 10, 200

def cells():
    c = (np.arange(G) + .5) / G; cs, cu = np.meshgrid(c, c, indexing="ij")          # [i,j] -> s index i, u index j
    return cs, cu, np.abs(cs - cu) <= W + 1e-9
def cell_points(seed):                                                          # K uniform locations in every cell
    rng = np.random.default_rng(seed); i, j = np.meshgrid(np.arange(G), np.arange(G), indexing="ij")
    base = np.stack([i.ravel(), j.ravel()], 1)[:, None, :]
    return ((base + rng.uniform(0, 1, (G * G, K, 2))) / G).reshape(-1, 2)        # (100*K, 2), cell-major

def centers():
    cs, cu, _ = cells(); return np.stack([cs.ravel(), cu.ravel()], 1)

VARIANTS = {   # x0-prediction diffusion ablations: details the paper leaves unspecified
    "glm_final": dict(base="GLM", select="final"), "glm_valcrps": dict(base="GLM", select="valcrps"),     # GLM checkpoint-selection ablations
    "x0_eta1": dict(eta=1.0), "x0_linfreq": dict(freq="lin"), "x0_noclip": dict(clip=None), "x0_steps200": dict(steps=200), "x0_eta1_linfreq": dict(eta=1.0, freq="lin"),
    "DiffusionEps": dict(base="DiffusionEps"),
    # leak-free checkpoint selection (validation CRPS on observed data only; no missing-region truth) for every diffusion variant
    "vc_x0": dict(select="valcrps"), "vc_snr": dict(base="DiffusionW", wmode="snr", select="valcrps"), "vc_V": dict(base="DiffusionV", select="valcrps"), "vc_eps": dict(base="DiffusionEps", select="valcrps"),
    # why does x0 fail? loss weighting (x0 net, SNR-weighted loss) and noise-schedule ablations
    "x0_w_snr": dict(base="DiffusionW", wmode="snr"), "x0_w_snr1": dict(base="DiffusionW", wmode="snr1"), "x0_w_minsnr5": dict(base="DiffusionW", wmode="minsnr5"),
    # capacity ablation (trunk width; default 128): x0 unweighted / x0 with SNR weight / v-prediction
    "cap_x0_w32": dict(width=32), "cap_snr_w32": dict(base="DiffusionW", wmode="snr", width=32), "cap_V_w32": dict(base="DiffusionV", width=32),
    "cap_x0_w64": dict(width=64), "cap_snr_w64": dict(base="DiffusionW", wmode="snr", width=64), "cap_V_w64": dict(base="DiffusionV", width=64),
    "cap_x0_w256": dict(width=256), "cap_snr_w256": dict(base="DiffusionW", wmode="snr", width=256), "cap_V_w256": dict(base="DiffusionV", width=256),
    "x0_linsched": dict(sched="linear"), "V_linsched": dict(base="DiffusionV", sched="linear"), "Eps_linsched": dict(base="DiffusionEps", sched="linear"),                                                              # eps-prediction under the literal Fig. 2 protocol
}
def run(job):
    """v2: literal Appendix A. Diffusion models are evaluated by a *grid sweep* (200 samples at each cell centre, A.5);
    the GLM is sampled at 200 uniformly drawn locations per cell (A.4); GLM uses constant lr, no EMA (A.4)."""
    from common import make_dataset, mu_fn, sigma_fn, gauss_kl
    from models import GLM, Diffusion, DiffusionV, DiffusionEps, DiffusionW
    name, seed = job[:2]; var = job[2] if len(job) > 2 else None; cs, cu, miss = cells()
    if var and VARIANTS[var].get("base"): name = VARIANTS[var]["base"]
    mu_c, sg_c = mu_fn(cs, cu).ravel(), sigma_fn(cs, cu).ravel(); ctr = centers()
    tr, ytr, va, yva = make_dataset(seed, 5000, 1000, "band", W)
    sel = np.sort(np.random.default_rng(1000 + seed).permutation(np.flatnonzero(miss.ravel()))[:14])   # fixed half of missing cells
    isglm = name == "GLM"
    spec = dict(VARIANTS[var]) if var else {}; nsteps = spec.pop("steps", 50); spec.pop("base", None); select = spec.pop("select", "missing_kl")
    ks = {} if isglm else {"steps": nsteps}
    selpts = cell_points(777 + seed).reshape(G * G, K, 2)[sel].reshape(-1, 2) if isglm else ctr[sel]
    def crit(m):                                                                   # paper's checkpoint criterion (uses missing-region truth!)
        x = m.sample(selpts, 1 if isglm else K, **ks).reshape(len(sel), K)
        return gauss_kl(mu_c[sel], sg_c[sel], x.mean(1), x.std(1, ddof=1) + 1e-6).mean()
    M = {"GLM": (GLM, 15000), "Diffusion": (Diffusion, 30000), "DiffusionV": (DiffusionV, 30000), "DiffusionEps": (DiffusionEps, 30000), "DiffusionW": (DiffusionW, 30000)}[name]
    if var and not isglm: M = (type("V_" + var, (M[0],), spec), M[1])
    if select == "final": ctr_ = [0]; crit = lambda m: (ctr_.__setitem__(0, ctr_[0] - 1), ctr_[0])[1]      # strictly decreasing -> last checkpoint wins
    if select == "valcrps": crit = None                                                                   # default: validation CRPS on observed data (no missing-region info)
    m = M[0](seed); m.fit(tr, ytr, steps=M[1], val=(va, yva), crit=crit, **({"ema": 0.0, "use_sched": False} if isglm else {}))
    def stats(x): return x.mean(1), x.std(1, ddof=1)
    xu = m.sample(cell_points(555 + seed), 1, **ks).reshape(G * G, K)                 # uniform-in-cell locations
    xc = m.sample(ctr, K, **ks)                                                      # cell centres (grid sweep)
    out = {}
    for tag, x in (("unif", xu), ("ctr", xc)):
        mh, sh = stats(x); out["mean_err_" + tag] = np.abs(mh - mu_c).reshape(G, G); out["std_err_" + tag] = np.abs(sh - sg_c).reshape(G, G)
        out["kl_" + tag] = gauss_kl(mu_c, sg_c, mh, sh + 1e-6).reshape(G, G)
    lit = "unif" if isglm else "ctr"                                                 # protocol-literal choice per model
    for k in ("mean_err", "std_err", "kl"): out[k] = out[f"{k}_{lit}"]
    f = (np.arange(50) + .5) / 50; fs, fu = np.meshgrid(f, f, indexing="ij"); xf = m.sample(np.stack([fs.ravel(), fu.ravel()], 1), K, **ks)
    np.savez_compressed(os.path.join(OUT, f"{var or name}_seed{seed}.npz"), fine_mean=xf.mean(1).reshape(50, 50), fine_std=xf.std(1, ddof=1).reshape(50, 50),
        miss=miss, train_pts=tr, best_step=m.best_step, hist=np.array(m.history), **out)
    return name, seed, m.best_step

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--only", default=""); a = ap.parse_args()
    if a.mode == "run":
        cs, cu, miss = cells(); print("observed/missing cells:", int((~miss).sum()), int(miss.sum()), flush=True)
        jobs = [(n, s) for s in range(a.seeds) for n in ("Diffusion", "GLM", "DiffusionV") if not os.path.exists(os.path.join(OUT, f"{n}_seed{s}.npz"))]
        with mp.get_context("spawn").Pool(a.workers) as p:
            for r in p.imap_unordered(run, jobs): print("done", r, flush=True)
    if a.mode == "ablate":              # x0-diffusion variants (details the paper leaves open); baseline = the existing 'Diffusion' runs
        jobs = [("GLM" if VARIANTS[v].get("base") else "Diffusion", s, v) for s in range(a.seeds) for v in VARIANTS if (not a.only or v in a.only.split(",")) and not os.path.exists(os.path.join(OUT, f"{v}_seed{s}.npz"))]
        print(len(jobs), "ablation jobs", flush=True)
        with mp.get_context("spawn").Pool(a.workers) as p:
            for r in p.imap_unordered(run, jobs): print("done", r, flush=True)

# ------------------------------------------------------------------ plotting (Fig. 2 layout: A setup, B mean, C std, D/E errors, with Lower bound)
PAPER = json.load(open(os.path.join(ROOT, "results", "paper_fig2_values.json")))   # bar heights read from the paper's Fig. 2 vector data
def lower_bound(seed=0):
    """Paper's 'Lower bound': error of estimating mean/std of the TRUE distribution from K=200 i.i.d. samples per cell."""
    from common import mu_fn, sigma_fn
    cs, cu, _ = cells(); rng = np.random.default_rng(seed); mu, sg = mu_fn(cs, cu), sigma_fn(cs, cu)
    x = rng.normal(mu[..., None], sg[..., None], size=(G, G, K))
    return np.abs(x.mean(-1) - mu), np.abs(x.std(-1, ddof=1) - sg)

def plot(model_for_maps="Diffusion", fname="fig2_replication_v2.png", bar_models=("Diffusion", "GLM"), seed=0, key_sfx=""):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from common import mu_fn, sigma_fn
    L = lambda n, s: np.load(os.path.join(OUT, f"{n}_seed{s}.npz"))
    lab = {"GLM": "GLM", "Diffusion": "BrainStateDiff", "DiffusionV": "DiffusionV (ours)", "LB": "Lower bound"}
    col = {"Diffusion": "#7b4fb8", "GLM": "#e0b04a", "DiffusionV": "#c2185b", "LB": "#4a4a4a"}
    f = (np.arange(50) + .5) / 50; fs, fu = np.meshgrid(f, f, indexing="ij"); ext = [0, 1, 0, 1]
    d = L(model_for_maps, seed); cy = dict(c="cyan", lw=1.2)
    lines = lambda a: (a.plot([0, .85], [.15, 1], **cy), a.plot([.15, 1], [0, .85], **cy))
    fig = plt.figure(figsize=(16, 6.6)); gs = fig.add_gridspec(2, 12, hspace=.6, wspace=2.6)
    a = fig.add_subplot(gs[0, 0:3]); band = np.abs(fs - fu) <= W
    a.imshow(np.where(band, np.nan, 1).T, origin="lower", extent=ext, cmap="Blues", vmin=0, vmax=2.2); lines(a)
    a.plot(*d["train_pts"][:400].T, ".", c="red", ms=2.5); a.set_xlabel("Stimulus"); a.set_ylabel("State"); a.set_title("A", loc="left", fontweight="bold")
    a.legend(handles=[Line2D([], [], c="cyan", lw=1.2, label="No observation"), Line2D([], [], marker=".", c="red", ls="", label="Observed sample")], fontsize=7, loc="upper center", bbox_to_anchor=(.5, -.28), frameon=False)
    for k, (z, t, vm, cm, lbl) in enumerate([(d["fine_mean"], "BrainStateDiff", (-2.5, 2.5), "viridis", "B"), (mu_fn(fs, fu), "Ground truth", (-2.5, 2.5), "viridis", None),
                                             (d["fine_std"], "BrainStateDiff", (0.1, 0.9), "magma", "C"), (sigma_fn(fs, fu), "Ground truth", (0.1, 0.9), "magma", None)]):
        a = fig.add_subplot(gs[0, [3, 5, 7, 9][k]:[5, 7, 9, 11][k]])
        im = a.imshow(z.T, origin="lower", extent=ext, vmin=vm[0], vmax=vm[1], cmap=cm); lines(a); a.set_xlabel("Stimulus"); a.set_title(t if model_for_maps == "Diffusion" or k % 2 else lab[model_for_maps], fontsize=9)
        if lbl: a.set_title(lbl, loc="left", fontweight="bold"); a.set_ylabel("State" if k == 0 else "")
        if k % 2: fig.colorbar(im, ax=a, fraction=.05, pad=.04).ax.set_title("mean" if k < 2 else "std", fontsize=8)
    lbm, lbs = lower_bound(seed)
    for k, (key, t, lb) in enumerate([("mean_err", "D", lbm), ("std_err", "E", lbs)]):
        a = fig.add_subplot(gs[1, 1 + 5 * k:6 + 5 * k]); names = list(bar_models) + ["LB"]; w = .8 / len(names)
        for i, n in enumerate(names):
            for j, reg in enumerate(("observed", "missing")):
                m = d["miss"]; e = lb if n == "LB" else L(n, seed)[key + key_sfx]; v = e[m if reg == "missing" else ~m]
                a.bar(j + (i - (len(names) - 1) / 2) * w, v.mean(), w, yerr=v.std(ddof=1) / np.sqrt(len(v)), capsize=3, color=col[n], label=lab[n] if j == 0 else None)
        a.set_xticks([0, 1]); a.set_xticklabels(["Observed\narea", "Missing\narea"]); a.set_ylabel("Estimation MAE"); a.set_title(t, loc="left", fontweight="bold")
        if k == 0: a.legend(fontsize=8, frameon=False)
    fig.suptitle(f"Replication of Fig. 2 (Appendix A protocol, seed {seed}); error bars: s.e.m. across cells", fontsize=9, y=.99)
    fig.savefig(os.path.join(FIG, fname), dpi=150, bbox_inches="tight"); plt.close(fig)

def table(seeds):
    lbm, lbs = lower_bound(0); m = np.load(os.path.join(OUT, "GLM_seed0.npz"))["miss"]
    out = ["| model (protocol-literal) | obs mean-err | miss mean-err | obs std-err | miss std-err | miss KL | best step |", "|---|---|---|---|---|---|---|",
           f"| Lower bound (K=200) | {lbm[~m].mean():.3f} | {lbm[m].mean():.3f} | {lbs[~m].mean():.3f} | {lbs[m].mean():.3f} | - | - |"]
    for sfx, nm in (("", "literal"), ("_unif", "all-uniform-in-cell"), ("_ctr", "all-cell-centre")):
        for n in ("GLM", "Diffusion", "DiffusionV"):
            R = [np.load(os.path.join(OUT, f"{n}_seed{s}.npz")) for s in range(seeds) if os.path.exists(os.path.join(OUT, f"{n}_seed{s}.npz"))]
            if not R: continue
            g = lambda k, reg: np.array([r[k + sfx][r["miss"] if reg else ~r["miss"]].mean() for r in R])
            f = lambda v: f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}"
            out.append(f"| {n} [{nm}] (n={len(R)}) | {f(g('mean_err', 0))} | {f(g('mean_err', 1))} | {f(g('std_err', 0))} | {f(g('std_err', 1))} | {f(g('kl', 1))} | {np.mean([int(r['best_step']) for r in R]):.0f} |")
    return "\n".join(out)
def ablation_table(seeds):
    names = ["Diffusion"] + [v for v in VARIANTS if not v.startswith("glm")] + ["DiffusionV", "GLM"] + [v for v in VARIANTS if v.startswith("glm")]
    out = ["| variant (n seeds) | D obs | D miss | E obs | E miss | miss KL | dist. to paper (BSD) |", "|---|---|---|---|---|---|---|",
           f"| **paper** (BrainStateDiff) | {PAPER['D']['observed']['BrainStateDiff']:.3f} | {PAPER['D']['missing']['BrainStateDiff']:.3f} | {PAPER['E']['observed']['BrainStateDiff']:.3f} | {PAPER['E']['missing']['BrainStateDiff']:.3f} | - | 0 |",
           f"| **paper** (GLM) | {PAPER['D']['observed']['GLM']:.3f} | {PAPER['D']['missing']['GLM']:.3f} | {PAPER['E']['observed']['GLM']:.3f} | {PAPER['E']['missing']['GLM']:.3f} | - | - |"]
    for n in names:
        R = [np.load(os.path.join(OUT, f"{n}_seed{s}.npz")) for s in range(seeds) if os.path.exists(os.path.join(OUT, f"{n}_seed{s}.npz"))]
        if not R: continue
        g = lambda k, reg: np.array([r[k][r["miss"] if reg else ~r["miss"]].mean() for r in R])
        v = [g("mean_err", 0).mean(), g("mean_err", 1).mean(), g("std_err", 0).mean(), g("std_err", 1).mean()]
        tgt = [PAPER["D"]["observed"]["BrainStateDiff"], PAPER["D"]["missing"]["BrainStateDiff"], PAPER["E"]["observed"]["BrainStateDiff"], PAPER["E"]["missing"]["BrainStateDiff"]]
        d = np.mean(np.abs(np.array(v) - np.array(tgt)))
        out.append(f"| {n} (n={len(R)}) | " + " | ".join(f"{x:.3f}" for x in v) + f" | {g('kl', 1).mean():.3f} | {d:.3f} |")
    return "\n".join(out)
if __name__ == "__main__" and a.mode == "plot":
    t2 = ablation_table(a.seeds); open(os.path.join(ROOT, "results", "paper_fig2_ablation_table.md"), "w").write(t2 + "\n"); print(t2)
    plot(); plot("DiffusionV", "fig2_replication_v2_DiffusionV.png", ("Diffusion", "DiffusionV", "GLM"))
    for sd in range(1, a.seeds): plot(seed=sd, fname=f"fig2_replication_v2_seed{sd}.png")
    t = table(a.seeds); open(os.path.join(ROOT, "results", "paper_fig2_v2_table.md"), "w").write(t + "\n"); print(t)
