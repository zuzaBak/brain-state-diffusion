"""Analogue of paper Table S1: trial-average fidelity. For every image, Pearson correlation (over the response PCs) between the REAL trial-averaged test response and the
SYNTHETIC trial average (within-key), and between synthetic image i and real image j != i (across-key).  Matched-state: y ~ p(.|s_test, u); cross-state: states borrowed from
test trials of a different image.  Ceiling: real train-average vs real test-average.  Generators fit on all real train trials (all pairings observed)."""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040"); JSONL = os.path.join(HERE, "results", "fidelity.jsonl")
GENS = ["ImgMean", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]

def corr_stats(A, B):                                   # A, B: (78, dy) per-image means -> within-key, across-key mean Pearson
    Az, Bz = A - A.mean(1, keepdims=True), B - B.mean(1, keepdims=True)
    C = (Az / np.linalg.norm(Az, axis=1, keepdims=True)) @ (Bz / np.linalg.norm(Bz, axis=1, keepdims=True)).T
    return float(np.diag(C).mean()), float((C.sum() - np.trace(C)) / (C.size - len(C)))

def run_job(j):
    import torch; torch.set_num_threads(1)
    from wf_models import MODELS as M
    t0 = time.time(); d = np.load(f"{D}/{j['mouse']}_proc{j.get('ytag', '')}.npz"); seed = j["seed"]
    s, u, y = d["train_s"], d["train_u"], d["train_y"]; ts, tu, ty = d["test_s"], d["test_u"], d["test_y"]
    imean = lambda yy, uu: np.stack([yy[uu == i].mean(0) for i in range(78)])
    real_te = imean(ty, tu); res = dict(j); res["ceiling"] = corr_stats(imean(y, u), real_te)
    m = M[j["model"]](seed, s.shape[1], y.shape[1]).fit((s, u, y), (d["val_s"], d["val_u"], d["val_y"]), steps=j["steps"])
    rng = np.random.default_rng(seed); perm = np.arange(len(tu))
    for _ in range(50):
        bad = tu[perm] == tu
        if not bad.any(): break
        perm[bad] = rng.integers(0, len(tu), bad.sum())
    for kind, ss in (("matched", ts), ("cross", ts[perm])):
        X = m.sample(ss, tu, 64).mean(1); res[kind] = corr_stats(imean(X, tu), real_te)
    res["time"] = time.time() - t0; return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default="_dy16"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--steps", type=int, default=12000); a = ap.parse_args()
    key = lambda r: (r["mouse"], r.get("ytag", "_dy16"), r["model"], r["seed"]); done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for j in (dict(mouse=a.mouse, ytag=a.ytag, model=m, seed=s, steps=a.steps) for s in range(a.seeds) for m in GENS) if key(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n"); print(f"[{n}/{len(jobs)}] {r['mouse']} {r['model']} s{r['seed']} matched={r['matched']} cross={r['cross']} ceil={r['ceiling']}", flush=True)
