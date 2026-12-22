"""Hybrid (run_residual.py) vs LinGauss and vs the plain neural models of confirm_std.py (same seeds 3..12, same alpha).
Paired per held-out trial (ES averaged over seeds), 95% trial bootstrap. -> results/residual_tables.md"""
import json, os
import numpy as np
from run_widefield import split
from wf_models import LinGauss, energy_score
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
C = [("mouse1", "high"), ("mouse1", "mid"), ("mouse2", "high"), ("mouse2", "mid")]; M = ["GaussMLP", "Flow", "DiffusionV"]
def load(d, c, m, reg="missing_glob"): return np.mean([np.load(os.path.join(RES, d, f"{c[0]}_{c[1]}_{m}_s{s}.npz"))[reg] for s in range(3, 13)], 0)
lin = {}
for c in C:
    S = split(c[1], c[0], "_st128"); tr = S["train"]; s, u, y = S["missing"]
    lin[c] = np.mean([energy_score(torch.tensor(LinGauss(k, tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"]).sample(s, u, 64), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).numpy() for k in range(3, 13)], 0)
rows = {c: [json.loads(l) for l in open(os.path.join(RES, f"residual_{c[0]}_{c[1]}.jsonl"))] for c in C}
head = "| model | " + " | ".join(f"{a} {b}" for a, b in C) + " |\n|" + "---|" * 5 + "\n"; rng = np.random.default_rng(0)
def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]"
out = ["# Hybrid: linear mean + neural residual, 10 seeds, held-out ES (global temperature)\n\n" + head]
out.append("| LinGauss (uncalibrated; its fitted temperature is 1.0) | " + " | ".join(f"{lin[c].mean():.3f}" for c in C) + " |\n")
for m in M:
    out.append(f"| {m} plain | " + " | ".join(f"{load('confirm_npz', c, m).mean():.3f}" for c in C) + " |\n")
    cells = []
    for c in C:
        v = [r["missing_glob"]["es"] for r in rows[c] if r["model"] == m]; assert len(v) == 10; cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
    out.append(f"| {m} hybrid | " + " | ".join(cells) + " |\n")
for title, f in (("hybrid minus plain", lambda c, m: load("residual_npz", c, m) - load("confirm_npz", c, m)), ("hybrid minus LinGauss", lambda c, m: load("residual_npz", c, m) - lin[c])):
    out.append(f"\n## {title}; negative = hybrid better [95% trial-bootstrap CI]\n\n" + head)
    for m in M: out.append(f"| {m} | " + " | ".join(ci(f(c, m)) for c in C) + " |\n")
out.append("\n## Hybrid: state gain (other-state ES minus true-state ES) | observed ES\n\n" + head)
for m in M:
    out.append(f"| {m} | " + " | ".join("%.3f \\| %.3f" % (np.mean([r["es_other"] - r["missing_glob"]["es"] for r in rows[c] if r["model"] == m]), np.mean([r["observed_glob"]["es"] for r in rows[c] if r["model"] == m])) for c in C) + " |\n")
    out.append(f"| {m} plain, observed | " + " | ".join(f"{load('confirm_npz', c, m, 'observed_glob').mean():.3f}" for c in C) + " |\n")
s = "".join(out); open(os.path.join(RES, "residual_tables.md"), "w").write(s); print(s)
