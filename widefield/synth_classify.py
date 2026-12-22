"""Small-scale version of the paper's Table S2 (mouse V1 widefield): do synthetic responses from a generative model help decode the image?
For each (mouse, generator, seed): fit p(y | s, u) on the REAL train trials (all pairings observed, val-ES checkpoint), then
  * matched-state synthetic data : y ~ p(. | s_i, u_i) for every real train trial i, K = scale copies
  * cross-state synthetic data   : y ~ p(. | s_j, u_i) with s_j the state of a random train trial of a DIFFERENT image (pairing never observed)
and train an MLP image classifier (78-way) on  (a) synthetic only, (b) synthetic pretraining + real fine-tuning.
Baseline: classifier on real train trials only.  All classifiers: early stopping on REAL val accuracy; report accuracy on REAL test trials.
Usage: python synth_classify.py --mouse mouse1 --seeds 5 --workers 4"""
import os, sys, json, time, argparse, copy, multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040"); OUT = os.path.join(HERE, "results"); JSONL = os.path.join(OUT, "synth_classify.jsonl")
GENS = ["ImgMean", "LinGauss", "GaussMLP", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
SCALES = (1, 10, 40)

def train_clf(Xtr, ytr, Xva, yva, Xte, yte, seed, init=None, steps=3000, lr=1e-3, bs=512, every=250):
    import torch, torch.nn as nn, torch.nn.functional as F
    torch.manual_seed(seed); g = torch.Generator().manual_seed(seed)
    T = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt)
    Xtr, ytr, Xva, yva, Xte, yte = T(Xtr), T(ytr, torch.long), T(Xva), T(yva, torch.long), T(Xte), T(yte, torch.long)
    net = init if init is not None else nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, 78))
    net = copy.deepcopy(net); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100); best = (-1, None)
    acc = lambda X, y: float((net(X).argmax(1) == y).float().mean())
    for it in range(steps):
        idx = torch.randint(0, len(ytr), (bs,), generator=g)
        loss = F.cross_entropy(net(Xtr[idx]), ytr[idx]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if (it + 1) % every == 0:
            with torch.no_grad(): a = acc(Xva, yva)
            if a > best[0]: best = (a, copy.deepcopy(net.state_dict()))
    net.load_state_dict(best[1])
    with torch.no_grad(): return acc(Xte, yte), best[0], net

def run_job(j):
    import torch; torch.set_num_threads(1)
    from wf_models import MODELS as M
    t0 = time.time(); mouse, name, seed = j["mouse"], j["model"], j["seed"]
    d = np.load(f"{D}/{mouse}_proc{j.get('ytag', '')}.npz"); P = {k: (d[f"{k}_s"], d[f"{k}_u"], d[f"{k}_y"]) for k in ("train", "val", "test")}
    (s, u, y), (vs, vu, vy), (_, tu, ty) = P["train"], P["val"], P["test"]
    mu, sd = y.mean(0), y.std(0) + 1e-8; nz = lambda a: (a - mu) / sd                     # standardise with REAL train statistics
    res = dict(j); res["real_only"], _, real_net = train_clf(nz(y), u, nz(vy), vu, nz(ty), tu, seed)
    m = M[name](seed, s.shape[1], y.shape[1]).fit((s, u, y), P["val"], steps=j["steps"]); res["best_step"] = getattr(m, "best_step", 0)
    rng = np.random.default_rng(seed); perm = np.arange(len(u))                           # cross-state: state of a random trial of a different image
    for _ in range(50):
        bad = u[perm] == u
        if not bad.any(): break
        perm[bad] = rng.integers(0, len(u), bad.sum())
    assert (u[perm] != u).all()
    K = max(SCALES); res["acc"] = {}
    for kind, ss in (("matched", s), ("cross", s[perm])):
        X = m.sample(ss, u, K)                                                             # (N, K, dy)
        res[f"{kind}_std_ratio"] = float(X.std(1, ddof=1).mean() / ((y - X.mean(1)).std() + 1e-8))
        for k in SCALES:
            Xs = nz(X[:, :k].transpose(1, 0, 2).reshape(-1, y.shape[1])); us = np.tile(u, k)    # rep-major, so the first k copies are a subset of K
            a_syn, _, net = train_clf(Xs, us, nz(vy), vu, nz(ty), tu, seed)
            a_ft, _, _ = train_clf(nz(y), u, nz(vy), vu, nz(ty), tu, seed, init=net, steps=1500, lr=3e-4)
            res["acc"][f"{kind}_x{k}"] = dict(synth_only=a_syn, finetune=a_ft)
    res["time"] = time.time() - t0; return res

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", default="mouse1"); ap.add_argument("--ytag", default=""); ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--workers", type=int, default=2); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--models", default=",".join(GENS)); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    key = lambda r: (r["mouse"], r.get("ytag", ""), r["model"], r["seed"])
    done = {key(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [dict(mouse=a.mouse, ytag=a.ytag, model=m, seed=s, steps=a.steps) for s in range(a.seeds) for m in a.models.split(",")]
    jobs = [j for j in jobs if key(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['mouse']} {r['model']} s{r['seed']} real={r['real_only']:.3f} matched_x10 synth={r['acc']['matched_x10']['synth_only']:.3f} cross_x10 synth={r['acc']['cross_x10']['synth_only']:.3f} ({r['time']:.0f}s)", flush=True)
