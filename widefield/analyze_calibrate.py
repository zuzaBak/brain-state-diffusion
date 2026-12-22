"""Aggregate results/calibrate.jsonl -> results/calibrate_tables{_YT}.md. usage: analyze_calibrate.py [ytag]"""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); YT = sys.argv[1] if len(sys.argv) > 1 else "_dy16"
R = [r for r in map(json.loads, open(f"{H}/results/calibrate.jsonl")) if r["ytag"] == YT]
G = ["GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps", "DiffusionSNR", "LowRankGauss"]
f = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{np.mean(v):.3f}"
out = []
for mo in ("mouse1", "mouse2"):
    for kind in ("high", "mid"):
        rr = [r for r in R if r["mouse"] == mo and r["kind"] == kind]
        if not rr: continue
        n = len({r["seed"] for r in rr})
        out += [f"## {mo}, {kind} pairings held out, {YT} (mean ± std over {n} seeds). raw = c=1, cal = global temperature fit on validation trials\n",
                "| model | n | c* | missing ES raw | missing ES cal | Δ | missing cov80 raw → cal | missing std-ratio raw → cal | observed ES raw → cal |", "|---|---|---|---|---|---|---|---|---|"]
        for g in G:
            q = [r for r in rr if r["model"] == g]
            if not q: continue
            a = [r["missing_raw"]["es"] for r in q]; b = [r["missing_cal"]["es"] for r in q]
            out.append(f"| {g} | {len(q)} | {f([r['c'] for r in q])} | {f(a)} | {f(b)} | {np.mean(b)-np.mean(a):+.3f} | {np.mean([r['missing_raw']['cov80'] for r in q]):.2f} → {np.mean([r['missing_cal']['cov80'] for r in q]):.2f} | "
                       f"{np.mean([r['missing_raw']['std_ratio'] for r in q]):.2f} → {np.mean([r['missing_cal']['std_ratio'] for r in q]):.2f} | {np.mean([r['observed_raw']['es'] for r in q]):.3f} → {np.mean([r['observed_cal']['es'] for r in q]):.3f} |")
        out.append("")
open(f"{H}/results/calibrate_tables{YT}.md", "w").write("\n".join(out)); print("\n".join(out))
