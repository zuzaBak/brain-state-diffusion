"""Cross-state generalisation on real widefield V1 data (mouse1, DANDI 002040).
Missing pairings: for every image, trials whose state PC1 falls in a per-image quantile range are never trained on.
  kind=high : PC1 >= 75th percentile of that image's train trials   (state extrapolation for the image)
  kind=mid  : 40th-60th percentile                                  (state interpolation, the paper's 'band' analogue)
  kind=none : no held-out pairings (upper bound)
Eval (real data => no ground-truth density): energy score, RMSE of sample mean, 80% interval coverage, on
  missing = held-out train trials + val/test trials in the same state range;  observed = test trials outside it.
Checkpoints are chosen by validation energy score on val-file trials OUTSIDE the missing range."""
import os, sys, json, time, itertools, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040"); OUT = os.path.join(HERE, "results"); os.makedirs(OUT, exist_ok=True)
JSONL = os.path.join(OUT, "widefield.jsonl")
MODELS = ["ImgMean", "LinGauss", "GaussMLP-noState", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]

def split(kind, mouse="mouse1", ytag=""):
    d = np.load(f"{D}/{mouse}_proc{ytag}.npz"); P = {k: (d[f"{k}_s"], d[f"{k}_u"], d[f"{k}_y"]) for k in ("train", "val", "test")}
    lo, hi = {"high": (75, 100), "mid": (40, 60), "low": (0, 25), "high40": (60, 100), "none": None}[kind] or (None, None)
    if lo is not None:                                   # per-image state thresholds from TRAIN trials only
        q = np.array([np.percentile(P["train"][0][P["train"][1] == i, 0], [lo, hi]) for i in range(78)])
    def miss(k):
        s, u, _ = P[k]
        return np.zeros(len(u), bool) if lo is None else (s[:, 0] >= q[u, 0]) & (s[:, 0] <= q[u, 1])
    sel = lambda k, m: tuple(a[m] for a in P[k])
    mt, mv, ms = miss("train"), miss("val"), miss("test")
    cat = lambda a, b: tuple(np.concatenate([x, y]) for x, y in zip(a, b))
    return dict(train=sel("train", ~mt), val=sel("val", ~mv),
                missing=cat(cat(sel("train", mt), sel("val", mv)), sel("test", ms)) if lo is not None else None,
                observed=sel("test", ~ms), n_missing_train=int(mt.sum()))

def score(model, ds, K=64):
    s, u, y = ds; x = model.sample(s, u, K)
    import torch; from wf_models import energy_score
    es = energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)).numpy()
    lo, hi = np.percentile(x, 10, 1), np.percentile(x, 90, 1)
    return dict(es=float(es.mean()), rmse=float(np.sqrt(((x.mean(1) - y) ** 2).mean())),
                cov80=float(((y >= lo) & (y <= hi)).mean()), std_ratio=float(x.std(1, ddof=1).mean() / (y - x.mean(1)).std())), es

def run_job(j):
    from wf_models import MODELS as M
    t0 = time.time(); S = split(j["kind"], j.get("mouse", "mouse1"), j.get("ytag", "")); tr = S["train"]
    if j["frac"] < 1:                                   # subsample training trials (data-scaling experiment)
        idx = np.random.default_rng(100 + j["seed"]).permutation(len(tr[0]))[: int(j["frac"] * len(tr[0]))]; tr = tuple(a[idx] for a in tr)
    m = M[j["model"]](j["seed"], tr[0].shape[1], tr[2].shape[1]).fit(tr, S["val"], steps=j["steps"])
    out = dict(j, best_step=getattr(m, "best_step", 0), n_train=len(tr[0]))
    arrs = {}
    for reg in ("missing", "observed"):
        if S[reg] is None: continue
        out[reg], arrs[f"es_{reg}"] = score(m, S[reg])
    np.savez_compressed(os.path.join(OUT, "wf_" + "_".join(f"{k}{v}" for k, v in j.items() if not (k == "mouse" and v == "mouse1")) + ".npz"), **arrs)
    out["time"] = time.time() - t0; return out

def jid(j): return "|".join(f"{k}={j[k]}" for k in ("model", "kind", "seed", "frac", "steps")) + ("" if j.get("mouse", "mouse1") == "mouse1" else "|" + j["mouse"]) + ("|" + j["ytag"] if j.get("ytag") else "")
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--kinds", default="high,mid,none"); ap.add_argument("--fracs", default="1.0"); ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default=""); ap.add_argument("--models", default=",".join(MODELS)); a = ap.parse_args()
    jobs = [dict(model=m, kind=k, seed=s, frac=float(f), steps=a.steps, mouse=a.mouse, **({"ytag": a.ytag} if a.ytag else {})) for f in a.fracs.split(",") for k in a.kinds.split(",")
            for s in range(a.seeds) for m in a.models.split(",")]
    done = {jid(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for j in jobs if jid(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {jid(r)} {r['time']:.0f}s miss_ES={r.get('missing', {}).get('es', float('nan')):.3f} obs_ES={r['observed']['es']:.3f}", flush=True)
