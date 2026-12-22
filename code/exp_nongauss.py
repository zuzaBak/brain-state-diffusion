"""Non-Gaussian extension: when does a generative model that can represent multimodality beat a Gaussian head?
Ground truth: y | s,u ~ w(s,u) N(m - d, c^2) + (1-w(s,u)) N(m + d, c^2),  m = mu(s,u) (paper Eq. S1),
  d = sep * (1 + 0.5 cos(2 pi (s+u))) / 2 * 2  (half-separation of the two modes), c = 0.35 * sigma(s,u) (paper Eq. S2), w = 0.5 + 0.25 sin(2 pi (s-u)).
sep=0 -> unimodal Gaussian control (same task family as the main experiments); sep>0 -> increasingly bimodal.
The same diagonal band |s-u|<=0.15 is missing from training. Metrics need no Gaussian assumption:
  W1 (1-D Wasserstein-1 between K generated samples and the K exact mixture quantiles), KS distance, |mean err|, |std err|.
Oracle floor = K i.i.d. draws from the true mixture. Checkpoint selection = validation CRPS on held-out OBSERVED data (no missing-region info).
Usage: python code/exp_nongauss.py [--workers 2] [--seps 0,0.5,1.0] [--seeds 3]"""
import argparse, json, os, sys, time, itertools, warnings
import numpy as np, multiprocessing as mp
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, HERE)
RES = os.path.join(ROOT, "results"); JSONL = os.path.join(RES, "nongauss.jsonl"); NPZ = os.path.join(RES, "nongauss_npz"); os.makedirs(NPZ, exist_ok=True)
MODELS = ["GLM", "GaussMLP", "MDN", "Flow", "Diffusion", "DiffusionV", "DiffusionEps"]
K = 256
import torch
def ndtr(x): return torch.special.ndtr(torch.as_tensor(np.asarray(x, dtype=np.float64))).numpy()   # scipy is not in the hw3 env

def mix_params(s, u, sep):
    from common import mu_fn, sigma_fn
    m = mu_fn(s, u); d = sep * (1 + 0.5 * np.cos(2 * np.pi * (s + u)))
    return m - d, m + d, 0.35 * sigma_fn(s, u), 0.5 + 0.25 * np.sin(2 * np.pi * (s - u))      # mean1, mean2, comp std, weight of comp 1
def draw(pts, sep, rng, k=1):
    m1, m2, c, w = [a[:, None] for a in mix_params(pts[:, 0], pts[:, 1], sep)]
    pick = rng.random((len(pts), k)) < w
    return np.where(pick, rng.normal(m1, c, (len(pts), k)), rng.normal(m2, c, (len(pts), k)))
def cdf(x, p, sep):                                                                      # x: (N,K)
    m1, m2, c, w = [a[:, None] for a in mix_params(p[:, 0], p[:, 1], sep)]
    return w * ndtr((x - m1) / c) + (1 - w) * ndtr((x - m2) / c)
def quantiles(p, sep, k=K):                                                              # exact mixture quantiles at levels (i+.5)/k, by bisection
    q = (np.arange(k) + .5) / k; m1, m2, c, w = [a[:, None] for a in mix_params(p[:, 0], p[:, 1], sep)]
    lo = np.minimum(m1, m2) - 8 * c; hi = np.maximum(m1, m2) + 8 * c; lo = np.broadcast_to(lo, (len(p), k)).copy(); hi = np.broadcast_to(hi, (len(p), k)).copy()
    for _ in range(50):
        mid = (lo + hi) / 2; below = cdf(mid, p, sep) < q[None]; lo = np.where(below, mid, lo); hi = np.where(below, hi, mid)
    return (lo + hi) / 2
def true_moments(p, sep):
    m1, m2, c, w = mix_params(p[:, 0], p[:, 1], sep); mu = w * m1 + (1 - w) * m2
    return mu, np.sqrt(c ** 2 + w * (1 - w) * (m1 - m2) ** 2)
def score(p, x, sep, Q=None):
    x = np.sort(x, 1); Q = quantiles(p, sep) if Q is None else Q; k = x.shape[1]; F = cdf(x, p, sep); i = np.arange(k)[None]
    ks = np.maximum(np.abs((i + 1) / k - F), np.abs(i / k - F)).max(1); mu, sd = true_moments(p, sep)
    return {"w1": float(np.abs(x - Q).mean()), "ks": float(ks.mean()), "mean_mae": float(np.abs(x.mean(1) - mu).mean()), "std_mae": float(np.abs(x.std(1, ddof=1) - sd).mean())}

def jid(j): return f"sep={j['sep']}|model={j['model']}|seed={j['seed']}"
def run_job(j):
    from common import sample_region, eval_points
    from models import MODELS
    from mdn import MDN
    M = dict(MODELS, MDN=MDN)
    t0 = time.time(); sep, seed = j["sep"], j["seed"]; rng = np.random.default_rng(seed)
    tr = sample_region(rng, 5000, "band", 0.15, 0.7, False); va = sample_region(rng, 1000, "band", 0.15, 0.7, False)
    ytr, yva = draw(tr, sep, rng)[:, 0], draw(va, sep, rng)[:, 0]
    model = M[j["model"]](seed); model.fit(tr, ytr, steps=15000 if j["model"] == "GLM" else j["steps"], val=(va, yva))
    ks = {"steps": 50} if j["model"] in ("Diffusion", "Flow", "DiffusionV", "DiffusionEps") else {}
    pts = eval_points("band", 0.15, 0.7); out = dict(j, best_step=model.best_step); arrs = {}
    for reg in ("missing", "observed"):
        p = pts[reg]; Q = quantiles(p, sep); x = model.sample(p, K, **ks)
        out[reg] = score(p, x, sep, Q); arrs[f"{reg}_pts"] = p[:12]; arrs[f"{reg}_samples"] = x[:12]
        if j["model"] == "GLM":                                                        # oracle floor (computed once per sep/seed, stored with the GLM row)
            out[reg + "_oracle"] = score(p, draw(p, sep, np.random.default_rng(999 + seed), K), sep, Q)
    np.savez_compressed(os.path.join(NPZ, jid(j).replace("|", "_").replace("=", "") + ".npz"), **arrs); out["time"] = time.time() - t0
    return out

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); ap.add_argument("--seps", default="0,0.5,1.0")
    ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--steps", type=int, default=12000); ap.add_argument("--models", default=",".join(MODELS)); a = ap.parse_args()
    done = {jid(json.loads(l)) for l in open(JSONL)} if os.path.exists(JSONL) else set()
    jobs = [dict(sep=float(sp), model=m, seed=s, steps=a.steps) for sp in a.seps.split(",") for s in range(a.seeds) for m in a.models.split(",")]
    jobs = [j for j in jobs if jid(j) not in done]; print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(run_job, jobs), 1):
            open(JSONL, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {jid(r)} {r['time']:.0f}s best={r['best_step']} miss_W1={r['missing']['w1']:.3f} obs_W1={r['observed']['w1']:.3f}", flush=True)
