"""Confirmation run: standardisation strength FIXED to the validation-selected values of the 3-seed sweep (results/std_alpha_tables.md),
new seeds 3..12, per-trial held-out ES saved for trial-level bootstrap. Usage: python confirm_std.py --mouse mouse1 --kind high"""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
from calibrate_pc import GRID, temper
from calibrate import metrics
# (mouse1 high, mouse1 mid, mouse2 high, mouse2 mid)
ALPHA = {"GaussMLP": (1.0, 1.0, 0.5, 1.0), "LowRankGauss": (0.0, 1.0, 0.25, 0.0), "Flow": (0.75,) * 4, "DiffusionV": (0.75,) * 4}
COND = [("mouse1", "high"), ("mouse1", "mid"), ("mouse2", "high"), ("mouse2", "mid")]
NPZ = os.path.join(HERE, "results", "confirm_npz"); os.makedirs(NPZ, exist_ok=True)

def run(j):
    import torch; from wf_models import MODELS as M, energy_score
    t0 = time.time(); S = split(j["kind"], j["mouse"], "_st128"); tr, val = S["train"], S["val"]
    sd = (tr[2].std(0) ** j["alpha"]).astype(np.float32); z = lambda d: (d[0], d[1], d[2] / sd)
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]); m.yscale = torch.tensor(sd); m.fit(z(tr), z(val), steps=12000)
    sample = lambda s, u, K: m.sample(s, u, K) * sd
    es = lambda x, y: energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).numpy()
    sub = np.random.default_rng(0).permutation(len(val[0]))[:600]; vs, vu, vy = (a[sub] for a in val); xv = sample(vs, vu, 32)
    ve = [float(es(temper(xv, g), vy).mean()) for g in GRID]; c = float(GRID[int(np.argmin(ve))])
    out = dict(j, c_global=c, best_step=m.best_step, val_es_glob=min(ve)); arrs = {}
    for reg in ("missing", "observed"):
        s, u, y = S[reg]; x = sample(s, u, 64); xc = temper(x, c)
        out[reg + "_raw"] = metrics(x, y); out[reg + "_glob"] = metrics(xc, y); arrs[reg + "_raw"] = es(x, y); arrs[reg + "_glob"] = es(xc, y)
    np.savez_compressed(os.path.join(NPZ, f"{j['mouse']}_{j['kind']}_{j['model']}_s{j['seed']}.npz"), **arrs); out["time"] = time.time() - t0; return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    i = COND.index((a.mouse, a.kind)); path = os.path.join(HERE, "results", f"confirm_{a.mouse}_{a.kind}.jsonl")
    done = {(r["model"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [dict(mouse=a.mouse, kind=a.kind, model=m, seed=s, alpha=al[i]) for s in range(3, 13) for m, al in ALPHA.items() if (m, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['model']} s{r['seed']} alpha={r['alpha']} miss ES {r['missing_glob']['es']:.3f} {r['time']:.0f}s", flush=True)
