"""Synthetic heteroscedastic-Gaussian benchmark + metrics.
Ground truth follows Sheng et al. (NeurIPS 2026, BrainStateDiff), Appendix A.1-A.2."""
import numpy as np

TWO_PI = 2 * np.pi

def mu_fn(s, u):
    return (np.sin(TWO_PI * u) + 0.8 * np.cos(TWO_PI * s)
            + 0.6 * np.sin(TWO_PI * (s + u)) + 1.2 * s * u)

def sigma_fn(s, u):
    z = -1 + 0.4 * np.sin(TWO_PI * s) + 0.3 * np.cos(TWO_PI * u) + 0.25 * np.sin(TWO_PI * (s - u))
    return 0.08 + np.log1p(np.exp(z))

# ---- region definitions -------------------------------------------------
# A "scenario" says which (s,u) pairs are MISSING from training.
#   band : |s-u| <= w            (interpolation; paper's setting, w=0.15)
#   ood  : u > u_max             (extrapolation: stimulus range never seen)
def missing_mask(s, u, kind="band", w=0.15, u_max=0.7):
    if kind == "band":
        return np.abs(s - u) <= w
    if kind == "ood":
        return u > u_max
    if kind == "none":
        return np.zeros_like(s, dtype=bool)
    raise ValueError(kind)

def sample_region(rng, n, kind, w, u_max, missing):
    """Rejection-sample n (s,u) uniformly from the missing (True) or observed (False) region."""
    out = np.zeros((0, 2))
    while len(out) < n:
        c = rng.uniform(0, 1, size=(4 * n, 2))
        m = missing_mask(c[:, 0], c[:, 1], kind, w, u_max)
        out = np.concatenate([out, c[m == missing]])
    return out[:n]

def make_dataset(seed, n_train=5000, n_val=1000, kind="band", w=0.15, u_max=0.7):
    rng = np.random.default_rng(seed)
    tr = sample_region(rng, n_train, kind, w, u_max, missing=False)
    va = sample_region(rng, n_val, kind, w, u_max, missing=False)
    def draw(c):
        return rng.normal(mu_fn(c[:, 0], c[:, 1]), sigma_fn(c[:, 0], c[:, 1]))
    return tr, draw(tr), va, draw(va)

# ---- evaluation ---------------------------------------------------------
def eval_points(kind, w, u_max, n=1000, seed=12345):
    """Fixed evaluation points, identical across models/seeds."""
    rng = np.random.default_rng(seed)
    return {"missing": sample_region(rng, n, kind, w, u_max, True) if kind != "none" else None,
            "observed": sample_region(rng, n, kind, w, u_max, False)}

def gauss_kl(mu, sig, mh, sh):
    """KL( N(mu,sig^2) || N(mh,sh^2) ), elementwise."""
    return np.log(sh / sig) + (sig ** 2 + (mu - mh) ** 2) / (2 * sh ** 2) - 0.5

def score_samples(pts, samples):
    """pts: (N,2); samples: (N,K) generated responses. Pointwise errors vs ground truth."""
    mu, sig = mu_fn(pts[:, 0], pts[:, 1]), sigma_fn(pts[:, 0], pts[:, 1])
    mh, sh = samples.mean(1), samples.std(1, ddof=1) + 1e-6
    return {"mean_mae": float(np.abs(mh - mu).mean()),
            "std_mae": float(np.abs(sh - sig).mean()),
            "kl": float(gauss_kl(mu, sig, mh, sh).mean())}

def oracle_samples(pts, K, seed=0):
    """Noise floor: K i.i.d. draws from the TRUE distribution (finite-K estimation error only)."""
    rng = np.random.default_rng(seed)
    mu, sig = mu_fn(pts[:, 0], pts[:, 1]), sigma_fn(pts[:, 0], pts[:, 1])
    return rng.normal(mu[:, None], sig[:, None], size=(len(pts), K))
