"""Internal per-PC standardisation at 128 PCs. Each neural model is trained on y/sd (sd per PC, training trials only); samples are
multiplied back by sd before checkpoint selection, calibration and scoring, so energy scores are on the SAME scale as the unstandardised
runs (unlike the _st128w ablation). Protocol otherwise identical to calibrate_pc.py: 12k steps, one global temperature fit on validation trials."""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
from calibrate import metrics, GENS
from calibrate_pc import GRID, temper
JSONL = os.path.join(HERE, "results", "std_internal.jsonl")

def run(j):
    import torch; from wf_models import MODELS as M, energy_score
    t0 = time.time(); S = split(j["kind"], j["mouse"], j["ytag"]); tr, val = S["train"], S["val"]
    sd = (tr[2].std(0) ** j.get("alpha", 1.0)).astype(np.float32)          # alpha: 0 = raw scale, 1 = full standardisation
    z = lambda d: (d[0], d[1], d[2] / sd)
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]); m.yscale = torch.tensor(sd)
    m.fit(z(tr), z(val), steps=j["steps"])
    sample = lambda s, u, K: m.sample(s, u, K) * sd
    sub = np.random.default_rng(0).permutation(len(val[0]))[:600]; vs, vu, vy = (a[sub] for a in val)
    xv = sample(vs, vu, 32); yv = torch.tensor(vy, dtype=torch.float32)
    ve = [float(energy_score(torch.tensor(temper(xv, g), dtype=torch.float32), yv).mean()) for g in GRID]
    c = float(GRID[int(np.argmin(ve))])
    out = dict(j, c_global=c, best_step=m.best_step, val_es_glob=min(ve), val_es_raw=float(energy_score(torch.tensor(xv, dtype=torch.float32), yv).mean()))
    for reg in ("missing", "observed"):
        s, u, y = S[reg]; x = sample(s, u, 64); out[reg + "_raw"] = metrics(x, y); out[reg + "_glob"] = metrics(temper(x, c), y)
    out["time"] = time.time() - t0; return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default="_st128"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kinds", default="high,mid"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--models", default=",".join(GENS)); ap.add_argument("--out", default=JSONL); ap.add_argument("--alpha", type=float, default=1.0); a = ap.parse_args()
    key = lambda r: (r["mouse"], r["ytag"], r["kind"], r["model"], r["seed"], r["steps"], r.get("alpha", 1.0))
    done = {key(json.loads(l)) for l in open(a.out)} if os.path.exists(a.out) else set()
    jobs = [j for j in (dict(mouse=a.mouse, ytag=a.ytag, kind=k, model=m, seed=s, steps=a.steps, alpha=a.alpha) for s in range(a.seeds) for k in a.kinds.split(",") for m in a.models.split(",")) if key(j) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs)):
            open(a.out, "a").write(json.dumps(r) + "\n")
            print(f"[{i+1}/{len(jobs)}] {r['model']} {r['kind']} s{r['seed']} c={r['c_global']:.2f} miss ES {r['missing_raw']['es']:.3f} glob {r['missing_glob']['es']:.3f} cov80 {r['missing_raw']['cov80']:.2f} {r['time']:.0f}s", flush=True)
