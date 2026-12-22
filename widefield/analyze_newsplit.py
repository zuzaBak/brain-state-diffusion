"""run_newsplit.py: plain vs linear-mean hybrid on unused state hold-outs. Paired per trial (ES averaged over 5 seeds), 95% trial bootstrap."""
import json, os
import numpy as np, torch
from run_widefield import split
from wf_models import LinGauss, energy_score
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
C = [("mouse1", "low"), ("mouse2", "low"), ("mouse1", "high40"), ("mouse2", "high40")]; M = ["GaussMLP", "Flow", "DiffusionV"]
load = lambda c, m, t: np.mean([np.load(os.path.join(RES, "newsplit_npz", f"{c[0]}_{c[1]}_{m}_s{s}_{t}.npz"))["missing_glob"] for s in range(5)], 0)
lin = {}
for c in C:
    S = split(c[1], c[0], "_st128"); tr = S["train"]; s, u, y = S["missing"]
    lin[c] = np.mean([energy_score(torch.tensor(LinGauss(k, tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"]).sample(s, u, 64), dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).numpy() for k in range(5)], 0)
rows = {c: [json.loads(l) for l in open(os.path.join(RES, f"newsplit_{c[0]}_{c[1]}.jsonl"))] for c in C}
head = "| model | " + " | ".join(f"{a} {b}" for a, b in C) + " |\n|" + "---|" * 5 + "\n"; rng = np.random.default_rng(0)
def ci(d):
    b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
    return f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}]"
out = ["# Unused state hold-outs, 5 seeds, held-out ES (global temperature)\n\n" + head, "| LinGauss | " + " | ".join(f"{lin[c].mean():.3f}" for c in C) + " |\n"]
for m in M:
    for t in ("plain", "hyb"):
        assert all(sum(r["model"] == m and r["hybrid"] == (t == "hyb") for r in rows[c]) == 5 for c in C)
        out.append(f"| {m} {t} | " + " | ".join(f"{load(c, m, t).mean():.3f}" for c in C) + " |\n")
for title, f in (("hybrid minus plain", lambda c, m: load(c, m, "hyb") - load(c, m, "plain")), ("hybrid minus LinGauss", lambda c, m: load(c, m, "hyb") - lin[c]), ("plain minus LinGauss", lambda c, m: load(c, m, "plain") - lin[c])):
    out.append(f"\n## {title}; negative = first is better [95% trial-bootstrap CI]\n\n" + head)
    for m in M: out.append(f"| {m} | " + " | ".join(ci(f(c, m)) for c in C) + " |\n")
s = "".join(out); open(os.path.join(RES, "newsplit_tables.md"), "w").write(s); print(s)
