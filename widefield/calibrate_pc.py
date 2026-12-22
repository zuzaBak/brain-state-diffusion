"""Per-PC-block temperature calibration. Train as run_widefield.py; then fit (a) one global temperature and (b) NB block temperatures
(blocks of consecutive PCs, ordered by variance) by coordinate descent on validation energy score (val trials outside the held-out range),
applied as x' = mean_K(x) + c_block (x - mean_K(x)). Evaluate missing/observed at raw, global, per-block."""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from run_widefield import split
from calibrate import metrics, GENS
JSONL = os.path.join(HERE, "results", "calibrate_pc.jsonl"); NB = 8
GRID = np.geomspace(0.25, 64, 25)
def temper(x, c): m = x.mean(1, keepdims=True); return m + c * (x - m)

def run(j):
    import torch; from wf_models import MODELS as M, energy_score
    t0 = time.time(); S = split(j["kind"], j["mouse"], j["ytag"]); tr = S["train"]
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"], steps=j["steps"]); D = tr[2].shape[1]
    sub = np.random.default_rng(0).permutation(len(S["val"][0]))[:600]; vs, vu, vy = (a[sub] for a in S["val"])
    xv = m.sample(vs, vu, 32); yv = torch.tensor(vy, dtype=torch.float32)
    ES = lambda c: float(energy_score(torch.tensor(temper(xv, c), dtype=torch.float32), yv).mean())
    bid = np.minimum(np.arange(D) * NB // D, NB - 1)                                    # block of each PC
    g = GRID[int(np.argmin([ES(c) for c in GRID]))]; cb = np.full(NB, g); cur = ES(np.full(D, g))
    for sweep in range(2):                                                                # coordinate descent over blocks
        for b in range(NB):
            best = (cur, cb[b])
            for c in GRID:
                t = cb.copy(); t[b] = c; v = ES(t[bid])
                if v < best[0]: best = (v, c)
            cur, cb[b] = best
    out = dict(j, c_global=float(g), c_blocks=[float(c) for c in cb], val_es_global=ES(np.full(D, g)), val_es_blocks=cur, val_es_raw=ES(np.ones(D)))
    for reg in ("missing", "observed"):
        s, u, y = S[reg]; x = m.sample(s, u, 64)
        out[reg + "_raw"] = metrics(x, y); out[reg + "_glob"] = metrics(temper(x, g), y); out[reg + "_blk"] = metrics(temper(x, cb[bid]), y)
    out["time"] = time.time() - t0; return out
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default="_st128"); ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kinds", default="high,mid"); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--models", default=",".join(GENS)); a = ap.parse_args()
    key = lambda r: (r["mouse"], r["ytag"], r["kind"], r["model"], r["seed"])
    done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for j in (dict(mouse=a.mouse, ytag=a.ytag, kind=k, model=m, seed=s, steps=a.steps) for s in range(a.seeds) for k in a.kinds.split(",") for m in a.models.split(",")) if key(j) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for i, r in enumerate(p.imap_unordered(run, jobs)):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{i+1}/{len(jobs)}] {r['model']} {r['kind']} s{r['seed']} cg={r['c_global']:.2f} blocks={np.round(r['c_blocks'],2).tolist()} miss ES {r['missing_raw']['es']:.3f} glob {r['missing_glob']['es']:.3f} blk {r['missing_blk']['es']:.3f} {r['time']:.0f}s", flush=True)
