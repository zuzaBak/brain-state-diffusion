import os, sys, json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, "results"); FIG = os.path.join(HERE, "figures"); os.makedirs(FIG, exist_ok=True)
MOUSE = sys.argv[1] if len(sys.argv) > 1 else "mouse1"; YT = sys.argv[2] if len(sys.argv) > 2 else ""; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 12000; SFX = ("" if MOUSE == "mouse1" else "_" + MOUSE) + YT + ("" if STEPS == 12000 else f"_{STEPS // 1000}k"); FSFX = ("" if MOUSE == "mouse1" else "_mouse" + MOUSE) + ("_ytag" + YT if YT else "")
rows = [json.loads(l) for l in open(os.path.join(R, "widefield.jsonl"))]
df = pd.json_normalize(rows).rename(columns=lambda c: c.replace(".", "_"))
if "mouse" not in df: df["mouse"] = "mouse1"
df["mouse"] = df["mouse"].fillna("mouse1"); df = df[df.mouse == MOUSE]
if "ytag" not in df: df["ytag"] = ""
df["ytag"] = df["ytag"].fillna(""); df = df[df.ytag == YT]
if "steps" in df: df = df[df.steps.fillna(12000) == STEPS]
ORDER = ["ImgMean", "LinGauss", "GaussMLP-noState", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps", "DiffusionSNR", "LowRankGauss"]
out = open(os.path.join(R, f"widefield_tables{SFX}.md"), "w")
def emit(s=""): print(s); out.write(s + "\n")
full = df[df.frac == 1.0]
for kind, title in [("high", "HIGH-state pairings held out (per-image top quartile of state PC1)"), ("mid", "MID-state pairings held out (per-image 40-60th pct)")]:
    s = full[full.kind == kind]
    if s.empty: continue
    emit(f"## {title}: mean ± std over seeds\n")
    emit("| model | n | missing ES | missing RMSE | missing cov80 | missing std-ratio | observed ES | observed cov80 |\n|---|---|---|---|---|---|---|---|")
    for m in ORDER:
        t = s[s.model == m]
        if t.empty: continue
        f = lambda c, d=3: f"{t[c].mean():.{d}f} ± {t[c].std():.{d}f}" if len(t) > 1 else f"{t[c].mean():.{d}f}"
        emit(f"| {m} | {len(t)} | {f('missing_es')} | {f('missing_rmse')} | {f('missing_cov80')} | {f('missing_std_ratio')} | {f('observed_es')} | {f('observed_cov80')} |")
    emit()
    # paired bootstrap over held-out trials (seed-averaged per-trial ES), difference vs ImgMean and vs GaussMLP
    def trial_es(m, reg):
        fs = glob.glob(os.path.join(R, f"wf_model{m}_kind{kind}_seed*_frac1.0_steps{STEPS}{FSFX}.npz"))
        return np.mean([np.load(f)[f"es_{reg}"] for f in fs], 0) if fs else None
    emit(f"Paired bootstrap over missing-region trials (seed-averaged per-trial energy score; negative = first model better), {kind}:\n")
    emit("| comparison | ΔES | 95% CI |\n|---|---|---|")
    rng = np.random.default_rng(0)
    for a, b in [("GaussMLP", "ImgMean"), ("GaussMLP", "GaussMLP-noState"), ("GaussMLP", "LinGauss"), ("Flow", "GaussMLP"), ("DiffusionV", "GaussMLP"),
                 ("DiffusionV", "Flow"), ("DiffusionV", "Diffusion"), ("DiffusionEps", "Diffusion"), ("DiffusionSNR", "GaussMLP"), ("DiffusionSNR", "Flow"), ("LowRankGauss", "GaussMLP"), ("LowRankGauss", "Flow"), ("LowRankGauss", "DiffusionV")]:
        x, y = trial_es(a, "missing"), trial_es(b, "missing")
        if x is None or y is None: continue
        d = x - y; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        emit(f"| {a} − {b} | {d.mean():+.4f} | [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}] |")
    emit()
none = full[full.kind == "none"]
if len(none):
    emit("## No held-out pairings (upper bound), observed-region test energy score\n\n| model | ES |\n|---|---|")
    for m in ORDER:
        t = none[none.model == m]
        if len(t): emit(f"| {m} | {t.observed_es.mean():.3f} ± {t.observed_es.std():.3f} |")
    emit()
sc = df[(df.kind == "high") & (df.frac < 1)]
if len(sc):
    emit("## Data scaling (high-state held out), missing ES vs fraction of training trials\n\n| frac | " + " | ".join(ORDER) + " |\n|---|" + "---|" * len(ORDER))
    for fr in sorted(df[df.kind == "high"].frac.unique()):
        t = df[(df.kind == "high") & (df.frac == fr)]
        emit(f"| {fr} | " + " | ".join(f"{t[t.model == m].missing_es.mean():.3f}" if (t.model == m).any() else "-" for m in ORDER) + " |")
    emit()
# figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for a, kind in zip(ax, ("high", "mid")):
    s = full[full.kind == kind]; ms = [m for m in ORDER if (s.model == m).any()]
    for i, m in enumerate(ms):
        t = s[s.model == m]
        a.bar(i, t.missing_es.mean(), yerr=t.missing_es.std(), capsize=2, color=f"C{i}")
    a.set_xticks(range(len(ms))); a.set_xticklabels(ms, rotation=40, ha="right", fontsize=8); a.set_title(f"{kind}-state held out: missing-region energy score ↓")
    lo = s.missing_es.min(); a.set_ylim(lo * 0.97, s.missing_es.max() * 1.02)
fig.tight_layout(); fig.savefig(os.path.join(FIG, f"fig_widefield_main{SFX}.png")); out.close()
