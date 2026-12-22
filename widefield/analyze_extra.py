"""run_extra.py: hybrid vs plain on PC2 hold-outs and with fewer training trials (`low`). ES averaged over 5 seeds per trial, 95% trial bootstrap."""
import json, os
import numpy as np, torch
from run_extra import split2
from wf_models import LinGauss, energy_score
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results"); M = ["GaussMLP", "Flow", "DiffusionV"]
T = lambda a: torch.tensor(a, dtype=torch.float32)
def load(c, m, t):
    mo, k, f = c; new = not (k == "low" and f == 1.0)      # low at 100% = run_newsplit.py results
    p = lambda s: os.path.join(RES, "extra_npz", f"{mo}_{k}_{m}_s{s}_{t}_f{f}.npz") if new else os.path.join(RES, "newsplit_npz", f"{mo}_{k}_{m}_s{s}_{t}.npz")
    return np.mean([np.load(p(s))["missing_glob"] for s in range(5)], 0)
def lin(c):
    out = []
    for k in range(5):
        S = split2(c[1], c[0], frac=c[2], seed=k); tr = S["train"]; s, u, y = S["missing"]
        out.append(energy_score(T(LinGauss(k, tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"]).sample(s, u, 64)), T(y)).numpy())
    return np.mean(out, 0)
rng = np.random.default_rng(0)
def ci(d):
    b = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)])
    return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]"
def table(title, C, names):
    L = {c: lin(c) for c in C}; E = {(c, m, t): load(c, m, t) for c in C for m in M for t in ("plain", "hyb")}
    head = "| model | " + " | ".join(names) + " |\n|" + "---|" * (len(C) + 1) + "\n"
    o = [f"# {title}: held-out ES (LinGauss uncalibrated; others global temperature)\n\n", head, "| LinGauss | " + " | ".join(f"{L[c].mean():.3f}" for c in C) + " |\n"]
    o += [f"| {m} {t} | " + " | ".join(f"{E[c, m, t].mean():.3f}" for c in C) + " |\n" for m in M for t in ("plain", "hyb")]
    for tt, f in (("hybrid minus plain", lambda c, m: E[c, m, "hyb"] - E[c, m, "plain"]), ("hybrid minus LinGauss", lambda c, m: E[c, m, "hyb"] - L[c]), ("plain minus LinGauss", lambda c, m: E[c, m, "plain"] - L[c])):
        o += [f"\n## {tt}; negative = first is better [95% CI]\n\n", head] + [f"| {m} | " + " | ".join(ci(f(c, m)) for c in C) + " |\n" for m in M]
    return "".join(o) + "\n"
if __name__ == "__main__":
    mm = ("mouse1", "mouse2"); A = [(m, k, 1.0) for k in ("pc2high", "pc2low") for m in mm]; B = [(m, "low", f) for m in mm for f in (0.1, 0.25, 0.5, 1.0)]
    s = table("State PC2 hold-outs", A, [f"{m} {k}" for m, k, _ in A]) + table("Training fraction, `low` split", B, [f"{m} {f:g}" for m, _, f in B])
    open(os.path.join(RES, "extra_tables.md"), "w").write(s); print(s)
