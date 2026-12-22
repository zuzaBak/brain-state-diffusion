"""x0 hybrid with alpha re-selected per split by mean VALIDATION ES over 5 seeds (x0_*.jsonl hybrid rows + x0sweep_*.jsonl)."""
import json, os
import numpy as np
from analyze_ablate import S, load, head, ci, RES
D, al, plain = {}, {}, {}
for c in S:
    seeds = range(3, 8) if c[1] in ("high", "mid") else range(5)
    first = [r for r in map(json.loads, open(os.path.join(RES, f"x0_{c[0]}_{c[1]}.jsonl"))) if r["hybrid"]]
    by = {}
    for r in first + [json.loads(l) for l in open(os.path.join(RES, f"x0sweep_{c[0]}_{c[1]}.jsonl"))]: by.setdefault(r["alpha"], {})[r["seed"]] = r
    assert all(len(v) == 5 for v in by.values()) and len(by) >= 4, (c, {k: len(v) for k, v in by.items()})
    al[c] = min(by, key=lambda a: np.mean([r["val_es_glob"] for r in by[a].values()]))
    tag = "_hyb" if al[c] == first[0]["alpha"] else f"_hyb_a{al[c]}"
    npz = lambda t: np.mean([np.load(os.path.join(RES, "x0_npz", f"{c[0]}_{c[1]}_Diffusion_s{s}{t}.npz"))["missing_glob"] for s in seeds], 0)
    D[c], plain[c] = npz(tag), npz("_plain")
    assert abs(D[c].mean() - np.mean([r["missing_glob"]["es"] for r in by[al[c]].values()])) < 1e-4, c
out = ["# x0 hybrid with re-selected alpha, held-out ES, 5 seeds\n\n" + head]
out.append("| selected alpha | " + " | ".join(f"{al[c]:g}" for c in S) + " |\n")
out.append("| x0 hybrid (re-selected) | " + " | ".join(f"{D[c].mean():.3f}" for c in S) + " |\n")
for t, f in (("minus x0 plain", lambda c: D[c] - plain[c]), ("minus GaussMLP hybrid", lambda c: D[c] - load(c, "hyb"))):
    out.append(f"\n## re-selected x0 hybrid {t} [95% trial-bootstrap CI]\n\n" + head + "| diff | " + " | ".join(ci(f(c)) for c in S) + " |\n")
s = "".join(out); open(os.path.join(RES, "x0sweep_tables.md"), "w").write(s); print(s)
