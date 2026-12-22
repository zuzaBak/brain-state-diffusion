"""Aggregate results/calibrate_pc.jsonl -> results/calibrate_pc_tables{_YT}.md. usage: analyze_calibrate_pc.py [ytag]
Missing-pairing ES: raw / one global temperature / 8 per-PC-block temperatures (mean over seeds)."""
import json, os, sys, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); YT = sys.argv[1] if len(sys.argv) > 1 else "_dy16"
R = [r for r in map(json.loads, open(f"{H}/results/calibrate_pc.jsonl")) if r["ytag"] == YT]
G = ["GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps", "DiffusionSNR", "LowRankGauss"]
out = []
for mo in ("mouse1", "mouse2"):
    for kind in ("high", "mid"):
        rr = [r for r in R if r["mouse"] == mo and r["kind"] == kind]
        if not rr: continue
        out += [f"## {mo}, {kind}, {YT} ({len({r['seed'] for r in rr})} seeds)\n",
                "| model | n | ES raw | ES global | ES per-block | cov80 raw → block | std-ratio raw → block | median block c (min–max) |", "|---|---|---|---|---|---|---|---|"]
        for g in G:
            q = [r for r in rr if r["model"] == g]
            if not q: continue
            m = lambda k, f: np.mean([r[k][f] for r in q]); cb = np.array([r["c_blocks"] for r in q])
            out.append(f"| {g} | {len(q)} | {m('missing_raw','es'):.3f} | {m('missing_glob','es'):.3f} | {m('missing_blk','es'):.3f} | {m('missing_raw','cov80'):.2f} → {m('missing_blk','cov80'):.2f} | "
                       f"{m('missing_raw','std_ratio'):.2f} → {m('missing_blk','std_ratio'):.2f} | {np.median(cb):.2f} ({cb.min():.2f}–{cb.max():.2f}) |")
        out.append("")
open(f"{H}/results/calibrate_pc_tables{YT}.md", "w").write("\n".join(out)); print("\n".join(out))
