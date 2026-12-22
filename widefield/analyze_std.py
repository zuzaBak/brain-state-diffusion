"""Standardisation-strength sweep: responses divided by sd**alpha inside each model (alpha=0 is the raw-scale run from calibrate_pc.jsonl).
alpha is chosen per model x mouse x held-out kind by mean validation ES (global temperature) over seeds; held-out ES is then read off.
-> results/std_alpha_tables.md"""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); load = lambda f: [json.loads(l) for l in open(os.path.join(HERE, "results", f))]
rows = []
for r in load("calibrate_pc.jsonl"):
    if r["ytag"] == "_st128": rows.append(dict(r, alpha=0.0, val_es_glob=r["val_es_global"]))
for a in (0.25, 0.5, 0.75, 1.0): rows += load(f"std_alpha{a}.jsonl")
M = ["GaussMLP", "LowRankGauss", "Flow", "Diffusion", "DiffusionV", "DiffusionEps", "DiffusionSNR"]; A = [0.0, 0.25, 0.5, 0.75, 1.0]
C = [("mouse1", "high"), ("mouse1", "mid"), ("mouse2", "high"), ("mouse2", "mid")]
def mean(mo, k, m, a, f):
    v = [f(r) for r in rows if (r["mouse"], r["kind"], r["model"], r["alpha"]) == (mo, k, m, a)]; assert len(v) == 3, (mo, k, m, a, len(v)); return float(np.mean(v))
head = "| model | " + " | ".join(f"{mo} {k}" for mo, k in C) + " |\n|" + "---|" * 5 + "\n"
out = ["# Standardisation strength (128 PCs, 3 seeds). Missing-pairing energy score, global temperature; lower is better.\n"]
for a in A:
    out.append(f"\n## alpha = {a}\n\n" + head + "".join(f"| {m} | " + " | ".join(f"{mean(mo, k, m, a, lambda r: r['missing_glob']['es']):.3f}" for mo, k in C) + " |\n" for m in M))
for tag, v in (("glob", "val_es_glob"),):
    out.append("\n## alpha selected on validation ES: held-out ES (selected alpha)\n\n" + head)
    for m in M:
        cells = []
        for mo, k in C:
            a = min(A, key=lambda a: mean(mo, k, m, a, lambda r: r[v])); cells.append(f"{mean(mo, k, m, a, lambda r: r['missing_glob']['es']):.3f} ({a})")
        out.append(f"| {m} | " + " | ".join(cells) + " |\n")
open(os.path.join(HERE, "results", "std_alpha_tables.md"), "w").write("".join(out)); print("".join(out))
