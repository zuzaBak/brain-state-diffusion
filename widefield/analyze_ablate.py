"""GaussMLP ablation (run_ablate.py) on all 8 splits: plain, residual-from-image-mean, residual-from-LinGauss, jointly trained linear skip.
Same 5 seeds per split (3..7 on high/mid, 0..4 on low/high40); per-trial seed-average, 95% trial bootstrap."""
import os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
S = [("mouse1", "high"), ("mouse2", "high"), ("mouse1", "low"), ("mouse2", "low"), ("mouse1", "high40"), ("mouse2", "high40"), ("mouse1", "mid"), ("mouse2", "mid")]
def path(c, v, s):
    m, k = c; old = k in ("high", "mid"); stem = f"{m}_{k}_GaussMLP"
    if v == "resnostate": return f"ablate_npz/{stem}-noState_s{s}_resnostate.npz"
    if v == "imgres": return f"ablate_npz/{stem}_s{s}_imgres.npz"
    if v == "linskip": return f"ablate_npz/{stem}-linskip_s{s}_linskip.npz"
    if v == "plain": return f"confirm_npz/{stem}_s{s}.npz" if old else f"newsplit_npz/{stem}_s{s}_plain.npz"
    return f"residual_npz/{stem}_s{s}.npz" if old else f"newsplit_npz/{stem}_s{s}_hyb.npz"
def load(c, v): return np.mean([np.load(os.path.join(RES, path(c, v, s)))["missing_glob"] for s in (range(3, 8) if c[1] in ("high", "mid") else range(5))], 0)
V = [("plain", "plain"), ("imgres", "image-mean + residual"), ("hyb", "LinGauss + residual"), ("linskip", "joint linear skip"), ("resnostate", "LinGauss + residual without state")]
D = {(c, v): load(c, v) for c in S for v, _ in V}
head = "| model | " + " | ".join(f"{a[-1].join(['m', ''])} {b}" for a, b in S) + " |\n|" + "---|" * 9 + "\n"; rng = np.random.default_rng(0)
def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
out = ["# GaussMLP ablation, held-out ES (global temperature), 5 seeds\n\n" + head]
for v, n in V: out.append(f"| {n} | " + " | ".join(f"{D[c, v].mean():.3f}" for c in S) + " |\n")
for a, b, t in (("imgres", "plain", "image-mean residual minus plain"), ("hyb", "imgres", "LinGauss residual minus image-mean residual"), ("linskip", "plain", "joint skip minus plain"), ("linskip", "hyb", "joint skip minus LinGauss residual"), ("resnostate", "hyb", "residual without state minus residual with state")):
    out.append(f"\n## {t} [95% trial-bootstrap CI]\n\n" + head + "| diff | " + " | ".join(ci(D[c, a] - D[c, b]) for c in S) + " |\n")
s = "".join(out); open(os.path.join(RES, "ablate_tables.md"), "w").write(s); print(s)
