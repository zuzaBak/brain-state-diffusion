"""Hybrid: closed-form LinGauss supplies the mean, a neural model learns the distribution of the residuals y - mean_lin(s,u).
alpha is applied to the residuals and FIXED to the confirmation values (confirm_std.ALPHA); seeds 3..12 match confirm_std.py,
so per-trial ES is paired with results/confirm_npz. Usage: python run_residual.py --mouse mouse1 --kind high"""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
from calibrate_pc import GRID, temper
from calibrate import metrics
from confirm_std import ALPHA, COND
NPZ = os.path.join(HERE, "results", "residual_npz")

def run(j):
    import torch; from wf_models import MODELS as M, LinGauss, ImgMean, energy_score
    t0 = time.time(); S = split(j["kind"], j["mouse"], "_st128"); tr, val = S["train"], S["val"]
    base = ImgMean if j.get("base", "lin") == "img" else LinGauss
    lin = base(j["seed"], tr[0].shape[1], tr[2].shape[1]).fit(tr, val)
    hyb = j.get("hybrid", True)                              # False = plain model through the same code path
    mean = lambda s, u: (lin._X(s, u) @ lin.W).astype(np.float32) * hyb
    res = lambda d: (d[0], d[1], d[2] - mean(d[0], d[1]))
    sd = (res(tr)[2].std(0) ** j["alpha"]).astype(np.float32); z = lambda d: (d[0], d[1], (d[2] - mean(d[0], d[1])) / sd)
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]); m.yscale = torch.tensor(sd); m.fit(z(tr), z(val), steps=j["steps"])
    sample = lambda s, u, K: (mean(s, u)[:, None] + m.sample(s, u, K) * sd).astype(np.float32)
    es = lambda x, y: energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).numpy()
    sub = np.random.default_rng(0).permutation(len(val[0]))[:600]; vs, vu, vy = (a[sub] for a in val); xv = sample(vs, vu, 32)
    ve = [float(es(temper(xv, g), vy).mean()) for g in GRID]; c = float(GRID[int(np.argmin(ve))])
    out = dict(j, c_global=c, best_step=m.best_step, val_es_glob=min(ve)); arrs = {}
    for reg in ("missing", "observed"):
        s, u, y = S[reg]; x = sample(s, u, 64); xc = temper(x, c)
        out[reg + "_raw"] = metrics(x, y); out[reg + "_glob"] = metrics(xc, y); arrs[reg + "_raw"] = es(x, y); arrs[reg + "_glob"] = es(xc, y)
    s, u, y = S["missing"]; rng = np.random.default_rng(j["seed"]); perm = rng.permutation(len(u))
    for _ in range(100):
        bad = u[perm] == u
        if not bad.any(): break
        perm[bad] = rng.integers(0, len(u), bad.sum())
    out["es_other"] = float(es(temper(sample(s[perm], u, 64), c), y).mean())
    np.savez_compressed(os.path.join(NPZ, f"{j['mouse']}_{j['kind']}_{j['model']}_s{j['seed']}{j.get('tag', '')}.npz"), **arrs); out["time"] = time.time() - t0; return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--out", default=None); a = ap.parse_args()
    i = COND.index((a.mouse, a.kind)); os.makedirs(NPZ, exist_ok=True)
    path = a.out or os.path.join(HERE, "results", f"residual_{a.mouse}_{a.kind}.jsonl")
    done = {(r["model"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [dict(mouse=a.mouse, kind=a.kind, model=m, seed=s, alpha=ALPHA[m][i], steps=a.steps) for s in range(3, 13) for m in ("GaussMLP", "Flow", "DiffusionV") if (m, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['model']} s{r['seed']} alpha={r['alpha']} miss ES {r['missing_glob']['es']:.3f} {r['time']:.0f}s", flush=True)
