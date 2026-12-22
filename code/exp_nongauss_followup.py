"""Follow-up to exp_nongauss.py: is the MDN vs diffusion/flow ordering on bimodal data due to (a) training-set size,
(b) training length, or (c) the number of mixture components? Same data, band, metrics and checkpoint rule.
(d) the width of the missing band |s-u| <= w (part "band").
Usage: python code/exp_nongauss_followup.py --part ntrain|steps|k|band"""
import argparse, json, os, sys, time, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import exp_nongauss as E
JSONL = os.path.join(E.RES, "nongauss_followup.jsonl")

def run_job(j):
    from common import sample_region, eval_points
    from models import MODELS
    from mdn import MDN
    class MDN2(MDN): K = 2
    class MDN10(MDN): K = 10
    M = dict(MODELS, MDN=MDN, MDN2=MDN2, MDN10=MDN10)
    t0 = time.time(); w = j.get("band", 0.15); sep, seed = j["sep"], j["seed"]; rng = np.random.default_rng(seed)
    tr = sample_region(rng, j["ntrain"], "band", w, 0.7, False); va = sample_region(rng, 1000, "band", w, 0.7, False)
    ytr, yva = E.draw(tr, sep, rng)[:, 0], E.draw(va, sep, rng)[:, 0]
    model = M[j["model"]](seed); model.fit(tr, ytr, steps=j["steps"], val=(va, yva))
    ks = {"steps": 50} if j["model"] in ("Flow", "DiffusionV", "DiffusionEps") else {}
    pts = eval_points("band", w, 0.7); out = dict(j, best_step=model.best_step)
    for reg in ("missing", "observed"): out[reg] = E.score(pts[reg], model.sample(pts[reg], E.K, **ks), sep)
    out["time"] = time.time() - t0; return out

def grid(part):
    if part == "band": return [dict(sep=sp, ntrain=5000, steps=12000, model=m, seed=s, band=w) for s in range(5) for sp in (0.5, 1.0) for w in (0.05, 0.25, 0.35) for m in ("GaussMLP", "MDN", "Flow", "DiffusionV", "DiffusionEps")]
    base = ["MDN", "Flow", "DiffusionV", "DiffusionEps"]
    models, ns, steps = {"ntrain": (["GaussMLP"] + base, [500, 1000, 2500, 10000], 12000), "steps": (base, [5000], 30000), "k": (["MDN2", "MDN10"], [5000], 12000)}[part]
    return [dict(sep=sp, ntrain=n, steps=steps, model=m, seed=s) for s in range(5) for sp in (0.5, 1.0) for n in ns for m in models]
key = lambda r: (r["sep"], r["ntrain"], r["steps"], r["model"], r["seed"], r.get("band", 0.15))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True, help="comma list of ntrain,steps,k,band"); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for p in a.part.split(",") for j in grid(p) if key(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {key(r)} {r['time']:.0f}s best={r['best_step']} miss_W1={r['missing']['w1']:.3f}", flush=True)
