"""Aggregate synth_classify.jsonl -> results/synth_classify_tables{SFX}.md + ../figures/fig_synth_classify{SFX}.png"""
import json, os, sys, numpy as np, collections
YT = sys.argv[1] if len(sys.argv) > 1 else "_dy16"; SFX = "" if YT == "_dy16" else YT
H = os.path.dirname(os.path.abspath(__file__)); R = [x for x in (json.loads(l) for l in open(f"{H}/results/synth_classify.jsonl")) if x.get("ytag", "_dy16") == YT]
GENS = ["ImgMean", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]; SC = (1, 10, 40)
f = lambda v: f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}"
out = []
for mouse in ("mouse1", "mouse2"):
    rr = [r for r in R if r["mouse"] == mouse]; real = [r["real_only"] for r in rr if r["model"] == GENS[0]]
    out.append(f"## {mouse} ({'16 response PCs, 5 seeds' if YT == '_dy16' else '128 response PCs, 3 seeds'}; chance = 0.013). Real-only classifier: {f(real)}\n")
    for mode, nm in (("synth_only", "synthetic only"), ("finetune", "synthetic pretrain + real finetune")):
        out += [f"**{nm}** (test accuracy on real trials)\n", "| generator | matched x1 | matched x10 | matched x40 | cross x1 | cross x10 | cross x40 | std-ratio matched / cross |", "|---|---|---|---|---|---|---|---|"]
        for g in GENS:
            q = [r for r in rr if r["model"] == g]
            out.append(f"| {g} | " + " | ".join(f(([r['acc'][f'{k}_x{s}'][mode] for r in q])) for k in ("matched", "cross") for s in SC)
                       + f" | {np.mean([r['matched_std_ratio'] for r in q]):.2f} / {np.mean([r['cross_std_ratio'] for r in q]):.2f} |")
        out.append("")
open(f"{H}/results/synth_classify_tables{SFX}.md", "w").write("\n".join(out)); print("\n".join(out))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharey="row")
for i, mouse in enumerate(("mouse1", "mouse2")):
    rr = [r for r in R if r["mouse"] == mouse]; real = np.mean([r["real_only"] for r in rr if r["model"] == GENS[0]])
    for j, kind in enumerate(("matched", "cross")):
        a = ax[i, j]
        for g in GENS:
            q = [r for r in rr if r["model"] == g]; m = [np.mean([r["acc"][f"{kind}_x{s}"]["synth_only"] for r in q]) for s in SC]; e = [np.std([r["acc"][f"{kind}_x{s}"]["synth_only"] for r in q], ddof=1) for s in SC]
            a.errorbar(range(3), m, e, marker="o", capsize=2, label=g)
        a.axhline(real, c="k", ls="--", lw=1, label="real-only"); a.set_xticks(range(3)); a.set_xticklabels([f"x{s}" for s in SC]); a.set_title(f"{mouse}, {kind}-state, synthetic only"); a.set_xlabel("synthetic : real"); a.set_ylabel("78-way test accuracy")
ax[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{H}/../figures/fig_synth_classify{SFX}.png", dpi=150)
