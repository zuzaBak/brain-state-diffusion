"""Run all experiments. Resumable: finished jobs (in results/results.jsonl) are skipped.
Usage:  python run_experiments.py [--workers 2] [--only main,band,ntrain,ood]"""
import argparse, json, os, sys, time, warnings, itertools
import numpy as np
import multiprocessing as mp
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results"); os.makedirs(os.path.join(RES, "npz"), exist_ok=True)
JSONL = os.path.join(RES, "results.jsonl")

NN_STEPS, GLM_STEPS = 12000, 15000          # GLM: 15k steps as in paper
SAMPLER_STEPS = {"Diffusion": 50, "Flow": 50, "DiffusionV": 50, "DiffusionEps": 50, "DiffusionSNR": 50}   # default sampler steps (paper: DDIM-50)
SWEEP = [1, 2, 3, 5, 10, 20, 50, 100, 200]
MODELS = ["GLM", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
EXTRA = ["DiffusionSNR"]                      # added later: x0 network with SNR-weighted loss

def job_id(j):
    return "|".join(f"{k}={j[k]}" for k in ("exp", "model", "seed", "kind", "w", "u_max", "n_train", "train_kind"))

def build_jobs(only):
    J = []
    def add(exp, seeds, models=MODELS, kind="band", w=0.15, u_max=0.7, n_train=5000, train_kind=None, sweep=False):
        for seed, m in itertools.product(seeds, models):
            J.append(dict(exp=exp, model=m, seed=seed, kind=kind, w=w, u_max=u_max, n_train=n_train,
                          train_kind=train_kind or kind, sweep=sweep and m in ("Diffusion", "Flow", "DiffusionV", "DiffusionEps", "DiffusionSNR")))
    S5, S3 = range(5), range(3)
    if "main" in only:                       # E1/E2: reproduction + model comparison (+ sampling-steps sweep)
        add("main", S5, sweep=True)
    if "snr" in only:                        # same setting as main, new model (+ sampling-steps sweep)
        add("main", S5, models=EXTRA, sweep=True)
    if "nogap" in only:                      # lower bound: trained on FULL plane, evaluated on the same band
        add("nogap", S3, kind="band", train_kind="none")
    if "band" in only:                       # E3: width of missing band
        for w in (0.05, 0.25, 0.35): add("band", S3, w=w)
    if "ntrain" in only:                     # E4: training-set size
        for n in (500, 1000, 2500, 10000): add("ntrain", S3, n_train=n)
    if "ood" in only:                        # E5: failure case, stimulus range never seen
        for um in (0.5, 0.7, 0.85): add("ood", S3, kind="ood", u_max=um)
    return J

def run_job(j):
    sys.path.insert(0, HERE)
    from common import make_dataset, eval_points, score_samples, missing_mask
    from models import MODELS as M
    t0 = time.time()
    tr, ytr, va, yva = make_dataset(j["seed"], j["n_train"], 1000, j["train_kind"], j["w"], j["u_max"])
    pts = eval_points(j["kind"], j["w"], j["u_max"])
    model = M[j["model"]](j["seed"])
    steps = GLM_STEPS if j["model"] == "GLM" else NN_STEPS
    model.fit(tr, ytr, steps=steps, val=(va, yva))
    ks = {"steps": SAMPLER_STEPS[j["model"]]} if j["model"] in SAMPLER_STEPS else {}
    out = dict(j, best_step=model.best_step, train_time=time.time() - t0,
               n_params=sum(p.numel() for p in model.net.parameters()))
    arrs = {"hist": np.array(model.history)}
    for reg in ("missing", "observed"):
        if pts[reg] is None: continue
        smp = model.sample(pts[reg], 64, **ks)
        out[reg] = score_samples(pts[reg], smp)
        arrs[f"{reg}_pts"] = pts[reg]; arrs[f"{reg}_mean"] = smp.mean(1); arrs[f"{reg}_std"] = smp.std(1, ddof=1)
    # dense grid for surface plots
    g = (np.arange(30) + 0.5) / 30; gs, gu = np.meshgrid(g, g, indexing="ij")
    gp = np.stack([gs.ravel(), gu.ravel()], 1); gsmp = model.sample(gp, 64, **ks)
    arrs["grid_mean"] = gsmp.mean(1).reshape(30, 30); arrs["grid_std"] = gsmp.std(1, ddof=1).reshape(30, 30)
    if j["sweep"]:                           # sampling-step ablation (no retraining)
        out["steps_sweep"] = {}
        for k in SWEEP:
            out["steps_sweep"][k] = {reg: score_samples(pts[reg], model.sample(pts[reg], 64, steps=k))
                                     for reg in ("missing", "observed")}
    np.savez_compressed(os.path.join(RES, "npz", job_id(j).replace("|", "_").replace("=", "") + ".npz"), **arrs)
    out["total_time"] = time.time() - t0
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--only", default="main,nogap,band,ntrain,ood")
    a = ap.parse_args()
    done = set()
    if os.path.exists(JSONL):
        done = {job_id(json.loads(l)) for l in open(JSONL)}
    jobs = [j for j in build_jobs(a.only.split(",")) if job_id(j) not in done]
    print(f"{len(jobs)} jobs to run ({len(done)} done)", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            with open(JSONL, "a") as f: f.write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {job_id(r)}  {r['total_time']:.0f}s best_step={r['best_step']} "
                  f"missing_kl={r.get('missing', {}).get('kl', float('nan')):.3f}", flush=True)
