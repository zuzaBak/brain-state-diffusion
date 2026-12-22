"""(1) Closed-form / no-state baselines with the SAME validation-fitted temperature as the neural models, on the same held-out trials.
(2) State use: held-out ES with the TRUE state vs the state of another held-out trial of a different image (same samples seed).
alpha = per-PC standardisation strength (see run_std.py). Usage: python baselines_state.py --mouse mouse1 --kind high"""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
from calibrate_pc import GRID, temper
from confirm_std import ALPHA, COND

def run(j):
    import torch; from wf_models import MODELS as M, energy_score
    t0 = time.time(); S = split(j["kind"], j["mouse"], "_st128"); tr, val = S["train"], S["val"]
    sd = (tr[2].std(0) ** j["alpha"]).astype(np.float32); z = lambda d: (d[0], d[1], d[2] / sd)
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]); m.yscale = torch.tensor(sd); m.fit(z(tr), z(val), steps=12000)
    sample = lambda s, u, K: m.sample(s, u, K) * sd
    es = lambda x, y: float(energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).mean())
    sub = np.random.default_rng(0).permutation(len(val[0]))[:600]; vs, vu, vy = (a[sub] for a in val); xv = sample(vs, vu, 32)
    c = float(GRID[int(np.argmin([es(temper(xv, g), vy) for g in GRID]))])
    s, u, y = S["missing"]; rng = np.random.default_rng(j["seed"]); perm = rng.permutation(len(u))
    for _ in range(100):
        bad = u[perm] == u
        if not bad.any(): break
        perm[bad] = rng.integers(0, len(u), bad.sum())
    out = dict(j, c_global=c, es_true=es(temper(sample(s, u, 64), c), y), es_other=es(temper(sample(s[perm], u, 64), c), y), es_true_raw=es(sample(s, u, 64), y))
    out["time"] = time.time() - t0; return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    i = COND.index((a.mouse, a.kind)); path = os.path.join(HERE, "results", f"basestate_{a.mouse}_{a.kind}.jsonl")
    cfg = [("ImgMean", 0.0), ("LinGauss", 0.0), ("GaussMLP-noState", 1.0), ("GaussMLP", ALPHA["GaussMLP"][i]), ("Flow", 0.0), ("Flow", 0.75), ("DiffusionV", 0.0), ("DiffusionV", 0.75)]
    done = {(r["model"], r["alpha"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [dict(mouse=a.mouse, kind=a.kind, model=m, alpha=al, seed=s) for s in range(5) for m, al in cfg if (m, al, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['model']} a{r['alpha']} s{r['seed']} true {r['es_true']:.3f} other {r['es_other']:.3f} {r['time']:.0f}s", flush=True)
