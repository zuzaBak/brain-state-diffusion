import json, os, sys, numpy as np
YT = sys.argv[1] if len(sys.argv) > 1 else "_dy16"; SFX = "" if YT == "_dy16" else YT
H = os.path.dirname(os.path.abspath(__file__)); L = lambda f: [x for x in (json.loads(l) for l in open(f"{H}/results/{f}.jsonl")) if x.get("ytag", "_dy16") == YT]
f = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"; out = []
F = L("fidelity"); G = ["ImgMean", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
for mo in ("mouse1", "mouse2"):
    r = [x for x in F if x["mouse"] == mo]; out += [f"## Fidelity, {mo} ({'5' if YT == '_dy16' else '3'} seeds). Noise ceiling real-train vs real-test avg: within {f([x['ceiling'][0] for x in r if x['model']=='ImgMean'])}\n",
        "| generator | matched within | matched across | cross within | cross across |", "|---|---|---|---|---|"]
    for g in G:
        q = [x for x in r if x["model"] == g]; out.append(f"| {g} | {f([x['matched'][0] for x in q])} | {f([x['matched'][1] for x in q])} | {f([x['cross'][0] for x in q])} | {f([x['cross'][1] for x in q])} |")
    out.append("")
S = L("state_use"); G2 = ["GaussMLP-noState", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
for mo in ("mouse1", "mouse2"):
    r = [x for x in S if x["mouse"] == mo]; out += [f"## State use, {mo} (test energy score; gain = ES(different state) - ES(true state))\n", "| model | true state | different state | mean state | gain (diff - true) | gain (mean - true) |", "|---|---|---|---|---|---|"]
    for g in G2:
        q = [x for x in r if x["model"] == g]; out.append(f"| {g} | {f([x['true'] for x in q])} | {f([x['different'] for x in q])} | {f([x['mean'] for x in q])} | {f([x['different']-x['true'] for x in q])} | {f([x['mean']-x['true'] for x in q])} |")
    out.append("")
open(f"{H}/results/fidelity_state_tables{SFX}.md", "w").write("\n".join(out)); print("\n".join(out))
