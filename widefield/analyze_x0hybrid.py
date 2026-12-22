"""run_x0hybrid.py: the paper's x0 diffusion, plain vs linear-mean hybrid; also compared with the hybrid GaussMLP on the same seeds."""
import os
import numpy as np
from analyze_ablate import S, load, head, ci, RES
def x0(c, t): return np.mean([np.load(os.path.join(RES, "x0_npz", f"{c[0]}_{c[1]}_Diffusion_s{s}_{t}.npz"))["missing_glob"] for s in (range(3, 8) if c[1] in ("high", "mid") else range(5))], 0)
D = {(c, t): x0(c, t) for c in S for t in ("plain", "hyb")}
out = ["# Paper's x0 diffusion, plain vs hybrid, held-out ES (global temperature), 5 seeds\n\n" + head]
for t in ("plain", "hyb"): out.append(f"| x0 {t} | " + " | ".join(f"{D[c, t].mean():.3f}" for c in S) + " |\n")
for title, f in (("x0 hybrid minus x0 plain", lambda c: D[c, "hyb"] - D[c, "plain"]), ("x0 hybrid minus GaussMLP hybrid", lambda c: D[c, "hyb"] - load(c, "hyb"))):
    out.append(f"\n## {title} [95% trial-bootstrap CI]\n\n" + head + "| diff | " + " | ".join(ci(f(c)) for c in S) + " |\n")
s = "".join(out); open(os.path.join(RES, "x0hybrid_tables.md"), "w").write(s); print(s)
