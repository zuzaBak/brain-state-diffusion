"""Post-hoc calibration test. Train each generator exactly as run_widefield.py, then fit ONE global temperature c on validation trials
(outside the held-out state range; the same data used for checkpoint selection) by minimising validation energy score of
x' = mean_K(x) + c (x - mean_K(x)) over a grid, and evaluate missing/observed trials at c=1 (raw) and c=c* (calibrated)."""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
JSONL = os.path.join(HERE, "results", "calibrate.jsonl"); GRID = np.round(np.arange(0.3, 3.01, 0.05), 3)
GENS = ["GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps", "DiffusionSNR", "LowRankGauss"]

def metrics(x, y):
    import torch; from wf_models import energy_score
    es = float(energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).mean())
    lo, hi = np.percentile(x, 10, 1), np.percentile(x, 90, 1)
    return dict(es=es, cov80=float(((y >= lo) & (y <= hi)).mean()), std_ratio=float(x.std(1, ddof=1).mean() / (y - x.mean(1)).std()))
def temper(x, c): m = x.mean(1, keepdims=True); return m + c * (x - m)

def run(j):
    from wf_models import MODELS as M
    t0 = time.time(); S = split(j["kind"], j["mouse"], j["ytag"]); tr = S["train"]
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"], steps=j["steps"])
    xv = m.sample(S["val"][0], S["val"][1], 64); yv = S["val"][2]
    import torch; from wf_models import energy_score
    v = [float(energy_score(torch.tensor(temper(xv, c), dtype=torch.float32), torch.tensor(yv, dtype=torch.float32)).mean()) for c in GRID]
    c = float(GRID[int(np.argmin(v))]); out = dict(j, c=c, val_es_raw=v[int(np.argmin(np.abs(GRID - 1)))], val_es_cal=min(v))
    for reg in ("missing", "observed"):
        s, u, y = S[reg]; x = m.sample(s, u, 64); out[reg + "_raw"] = metrics(x, y); out[reg + "_cal"] = metrics(temper(x, c), y)
    out["time"] = time.time() - t0; return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default="_dy16"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--kinds", default="high,mid"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--models", default=",".join(GENS)); a = ap.parse_args()
    key = lambda r: (r["mouse"], r["ytag"], r["kind"], r["model"], r["seed"])
    done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for j in (dict(mouse=a.mouse, ytag=a.ytag, kind=k, model=m, seed=s, steps=a.steps) for s in range(a.seeds) for k in a.kinds.split(",") for m in a.models.split(",")) if key(j) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs)):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{i+1}/{len(jobs)}] {r['model']} {r['kind']} s{r['seed']} c*={r['c']:.2f} miss ES {r['missing_raw']['es']:.3f}->{r['missing_cal']['es']:.3f} {r['time']:.0f}s", flush=True)
