"""Confirmation of the standardisation result (confirm_std.py): 10 new seeds, alpha fixed in advance.
Differences are paired per trial (ES averaged over seeds) with a 95% bootstrap CI over held-out trials. -> results/confirm_tables.md"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, "results")
C = [("mouse1", "high"), ("mouse1", "mid"), ("mouse2", "high"), ("mouse2", "mid")]; M = ["GaussMLP", "LowRankGauss", "Flow", "DiffusionV"]
head = "| model | " + " | ".join(f"{a} {b}" for a, b in C) + " |\n|" + "---|" * 5 + "\n"
rows = {c: [json.loads(l) for l in open(os.path.join(RES, f"confirm_{c[0]}_{c[1]}.jsonl"))] for c in C}
out = ["# Confirmation: 10 new seeds (3-12), 128 PCs, held-out (missing) pairings\n"]; rng = np.random.default_rng(0)
for tag in ("glob", "raw"):
    out.append(f"\n## Energy score, {'global temperature' if tag == 'glob' else 'raw samples'} (mean ± std over seeds)\n\n" + head)
    for m in M:
        cells = []
        for c in C:
            v = [r[f"missing_{tag}"]["es"] for r in rows[c] if r["model"] == m]; assert len(v) == 10; cells.append(f"{np.mean(v):.3f} ± {np.std(v):.3f}")
        out.append(f"| {m} | " + " | ".join(cells) + " |\n")
    out.append(f"\n## DiffusionV minus baseline ({tag}); negative = V better. [95% trial-bootstrap CI]\n\n" + head.replace("model", "baseline"))
    for m in M[:-1]:
        cells = []
        for c in C:
            per = lambda mm: np.mean([np.load(os.path.join(RES, "confirm_npz", f"{c[0]}_{c[1]}_{mm}_s{s}.npz"))[f"missing_{tag}"] for s in range(3, 13)], 0)
            d = per("DiffusionV") - per(m); b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
            cells.append(f"{d.mean():+.4f} [{np.percentile(b, 2.5):+.4f}, {np.percentile(b, 97.5):+.4f}] (n={len(d)})")
        out.append(f"| {m} | " + " | ".join(cells) + " |\n")
s = "".join(out); open(os.path.join(RES, "confirm_tables.md"), "w").write(s); print(s)
