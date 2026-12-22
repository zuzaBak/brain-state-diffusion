"""Analogue of paper Tables S6/S8: does the model USE the brain state?  On held-out real test trials compare the energy score of samples conditioned on
 (a) the TRUE state, (b) a DIFFERENT state (state of a random test trial of another image), (c) the mean state (zeros; states are standardised PCs).
Gain = ES(different) - ES(true) > 0 means trial-specific state information is exploited.  Generators fit on all real train trials."""
import os, sys, json, time, argparse, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040"); JSONL = os.path.join(HERE, "results", "state_use.jsonl")
GENS = ["GaussMLP-noState", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]

def run_job(j):
    import torch; torch.set_num_threads(1)
    from wf_models import MODELS as M, energy_score
    t0 = time.time(); d = np.load(f"{D}/{j['mouse']}_proc{j.get('ytag', '')}.npz"); seed = j["seed"]
    s, u, y = d["train_s"], d["train_u"], d["train_y"]; ts, tu, ty = d["test_s"], d["test_u"], d["test_y"]
    m = M[j["model"]](seed, s.shape[1], y.shape[1]).fit((s, u, y), (d["val_s"], d["val_u"], d["val_y"]), steps=j["steps"])
    rng = np.random.default_rng(seed); perm = np.arange(len(tu))
    for _ in range(50):
        bad = tu[perm] == tu
        if not bad.any(): break
        perm[bad] = rng.integers(0, len(tu), bad.sum())
    res = dict(j, state_mean_abs=float(np.abs(s).mean()))
    for kind, ss in (("true", ts), ("different", ts[perm]), ("mean", np.zeros_like(ts))):
        x = m.sample(ss, tu, 64); res[kind] = float(energy_score(torch.tensor(x, dtype=torch.float32), torch.tensor(ty, dtype=torch.float32)).mean())
    res["time"] = time.time() - t0; return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default="_dy16"); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--steps", type=int, default=12000); a = ap.parse_args()
    key = lambda r: (r["mouse"], r.get("ytag", "_dy16"), r["model"], r["seed"]); done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [j for j in (dict(mouse=a.mouse, ytag=a.ytag, model=m, seed=s, steps=a.steps) for s in range(a.seeds) for m in GENS) if key(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n"); print(f"[{n}/{len(jobs)}] {r['mouse']} {r['model']} s{r['seed']} true={r['true']:.3f} diff={r['different']:.3f} mean={r['mean']:.3f}", flush=True)
