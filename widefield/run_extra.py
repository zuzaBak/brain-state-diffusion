"""Two pre-specified follow-ups of the linear-mean hybrid (same models, alpha = the mouse's `high` value, seeds 0..4, 12k steps as run_newsplit.py).
A) new state axis: hold out the top/bottom 25% of state PC2 per image (every earlier split used PC1):  --kind pc2high | pc2low
B) data scaling:   `low` split with a random fraction of the training trials (validation set kept whole):  --kind low --frac 0.25
Usage: python run_extra.py --mouse mouse1 --kind pc2high [--frac 1.0]"""
import os, json, argparse, multiprocessing as mp
import numpy as np
import run_residual, run_widefield
from confirm_std import ALPHA, COND
HERE = os.path.dirname(os.path.abspath(__file__)); NPZ = os.path.join(HERE, "results", "extra_npz")

def split2(kind, mouse, ytag="_st128", frac=1.0, seed=0):
    if kind.startswith("pc2"):
        d = np.load(f"{run_widefield.D}/{mouse}_proc{ytag}.npz"); P = {k: (d[f"{k}_s"], d[f"{k}_u"], d[f"{k}_y"]) for k in ("train", "val", "test")}
        ts, tu, _ = P["train"]; lohi = {"pc2high": [75, 100], "pc2low": [0, 25]}[kind]
        q = np.array([np.percentile(ts[tu == i, 1], lohi) for i in range(78)])     # per-image thresholds from TRAIN trials only
        M = {k: (s[:, 1] >= q[u, 0]) & (s[:, 1] <= q[u, 1]) for k, (s, u, _) in P.items()}
        sel = lambda k, m: tuple(a[m] for a in P[k])
        S = dict(train=sel("train", ~M["train"]), val=sel("val", ~M["val"]), observed=sel("test", ~M["test"]),
                 missing=tuple(np.concatenate(x) for x in zip(*(sel(k, M[k]) for k in ("train", "val", "test")))))
    else: S = run_widefield.split(kind, mouse, ytag)
    if frac < 1:
        tr = S["train"]; idx = np.random.default_rng(100 + seed).permutation(len(tr[0]))[: int(frac * len(tr[0]))]; S["train"] = tuple(a[idx] for a in tr)
    return S

def run(j):
    run_residual.NPZ = NPZ; run_residual.split = lambda k, m, y: split2(k, m, y, j["frac"], j["seed"]); return run_residual.run(j)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True, choices=["pc2high", "pc2low", "low"])
    ap.add_argument("--frac", type=float, default=1.0); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    i = COND.index((a.mouse, "high")); os.makedirs(NPZ, exist_ok=True)
    path = os.path.join(HERE, "results", f"extra_{a.mouse}_{a.kind}_f{a.frac}.jsonl")
    done = {(r["model"], r["hybrid"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [dict(mouse=a.mouse, kind=a.kind, frac=a.frac, model=m, hybrid=h, tag=f"_{'hyb' if h else 'plain'}_f{a.frac}", seed=s, alpha=ALPHA[m][i], steps=12000)
            for s in range(5) for m in ("GaussMLP", "Flow", "DiffusionV") for h in (False, True) if (m, h, s) not in done]
    if a.smoke:
        S = split2(a.kind, a.mouse, frac=a.frac); print({k: len(S[k][0]) for k in ("train", "val", "missing", "observed")})
        r = run(dict(jobs[1], steps=1000, tag="_SMOKE")); print(r["missing_glob"], r["time"]); raise SystemExit
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['model']} hybrid={r['hybrid']} s{r['seed']} miss ES {r['missing_glob']['es']:.3f} {r['time']:.0f}s", flush=True)
