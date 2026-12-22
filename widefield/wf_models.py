"""Vector-valued conditional generators p(y | s, u) for the widefield task.  y in R^DY (PCs of the evoked map),
s in R^DS (PCs of pre-stimulus activity = brain state), u = image id (learned embedding)."""
import math, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1)
import os
NU = 78; EMB = 16; WIDTH = int(os.environ.get('WF_WIDTH', '128'))     # trunk width (128 default; larger for the high-dimensional spatiotemporal responses)
_TF = torch.exp(-math.log(10000) * torch.arange(32) / 32)
def time_emb(t): a = 1000 * t[:, None] * _TF[None]; return torch.cat([torch.sin(a), torch.cos(a)], -1)

class Trunk(nn.Module):
    def __init__(self, ds, dy, out_dim, use_y, use_t, width=None, depth=4, use_s=True):
        super().__init__(); width = width or WIDTH
        self.use_y, self.use_t, self.use_s = use_y, use_t, use_s
        self.emb = nn.Embedding(NU, EMB)
        d, layers = (ds if use_s else 0) + EMB + (dy if use_y else 0) + (64 if use_t else 0), []
        for _ in range(depth): layers += [nn.Linear(d, width), nn.SiLU()]; d = width
        layers.append(nn.Linear(d, out_dim)); self.net = nn.Sequential(*layers)
    def forward(self, s, u, y=None, t=None):
        h = [self.emb(u)]
        if self.use_s: h.append(s)
        if self.use_y: h.append(y)
        if self.use_t: h.append(time_emb(t))
        return self.net(torch.cat(h, -1))

def energy_score(x, y):
    """x (N,K,D) samples, y (N,D) targets -> (N,) energy score (lower is better)."""
    a = (x - y[:, None]).norm(dim=-1).mean(1)
    b = torch.cdist(x, x).mean((1, 2)) * x.shape[1] / (x.shape[1] - 1) * 0.5
    return a - b

class Base:
    sel_kw = {}; use_s = True; yscale = 1.0   # per-PC scale used to score checkpoints on the original response scale
    def __init__(self, seed, ds, dy): self.seed, self.ds, self.dy = seed, ds, dy
    def fit(self, tr, val, steps=12000, bs=128, lr=1e-3, wd=1e-4, ema=0.999, every=500, KC=16):
        torch.manual_seed(self.seed); T = lambda a, dt: torch.tensor(a, dtype=dt)
        s, u, y = T(tr[0], torch.float32), T(tr[1], torch.long), T(tr[2], torch.float32)
        vs, vu, vy = T(val[0], torch.float32), T(val[1], torch.long), T(val[2], torch.float32)
        self.build(); params = list(self.net.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
        self.ema_net = copy.deepcopy(self.net); ep = list(self.ema_net.parameters())
        g = torch.Generator().manual_seed(self.seed); best, hist = (1e9, None, 0), []
        for it in range(steps):
            idx = torch.randint(0, len(y), (bs,), generator=g)
            loss = self.loss(self.net, s[idx], u[idx], y[idx], g)
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(params, 1.0); opt.step(); sched.step()
            with torch.no_grad(): torch._foreach_mul_(ep, ema); torch._foreach_add_(ep, params, alpha=1 - ema)
            if (it + 1) % every == 0:
                with torch.no_grad():
                    xs = self._sample(vs.repeat_interleave(KC, 0), vu.repeat_interleave(KC, 0), torch.Generator().manual_seed(4321), **self.sel_kw)
                    es = float(energy_score(xs.reshape(len(vy), KC, -1) * self.yscale, vy * self.yscale).mean())
                hist.append((it + 1, float(loss), es))
                if es < best[0]: best = (es, copy.deepcopy(self.ema_net.state_dict()), it + 1)
        self.ema_net.load_state_dict(best[1]); self.best_step = best[2]; self.history = hist; return self
    @torch.no_grad()
    def sample(self, s, u, K, **kw):
        s = torch.tensor(np.repeat(s, K, 0), dtype=torch.float32); u = torch.tensor(np.repeat(u, K), dtype=torch.long)
        g = torch.Generator().manual_seed(self.seed + 999)
        return self._sample(s, u, g, **kw).numpy().reshape(-1, K, self.dy)

class GaussMLP(Base):
    name = "GaussMLP"
    def build(self): self.net = Trunk(self.ds, self.dy, 2 * self.dy, False, False, use_s=self.use_s)
    def _o(self, net, s, u): o = net(s, u); return o[:, :self.dy], o[:, self.dy:].clamp(-8, 4)
    def loss(self, net, s, u, y, g):
        m, lv = self._o(net, s, u); return (0.5 * (lv + (y - m) ** 2 * torch.exp(-lv))).sum(1).mean()
    def _sample(self, s, u, g):
        m, lv = self._o(self.ema_net, s, u); return m + torch.exp(0.5 * lv) * torch.randn(m.shape, generator=g)
class GaussMLPNoState(GaussMLP): name = "GaussMLP-noState"; use_s = False

class LowRankGauss(Base):
    """Heteroscedastic full-covariance Gaussian: y ~ N(m(s,u), diag(exp(lv(s,u))) + F(s,u) F(s,u)^T), rank R. Exact NLL via Woodbury / determinant lemma."""
    name = "LowRankGauss"; R = 16
    def build(self): self.net = Trunk(self.ds, self.dy, 2 * self.dy + self.dy * self.R, False, False, use_s=self.use_s)
    def _o(self, net, s, u):
        o = net(s, u); d = self.dy
        return o[:, :d], o[:, d:2 * d].clamp(-8, 4), 0.1 * o[:, 2 * d:].reshape(len(o), d, self.R)
    def loss(self, net, s, u, y, g):
        m, lv, Fm = self._o(net, s, u); r = y - m; Di = torch.exp(-lv)                      # D^-1 (diag)
        A = torch.eye(self.R)[None] + torch.einsum("bdr,bd,bdq->brq", Fm, Di, Fm)             # I + F^T D^-1 F
        Fr = torch.einsum("bdr,bd,bd->br", Fm, Di, r)                                          # F^T D^-1 r
        quad = (r ** 2 * Di).sum(1) - (Fr * torch.linalg.solve(A, Fr[..., None])[..., 0]).sum(1)
        return (0.5 * (lv.sum(1) + torch.linalg.slogdet(A)[1] + quad)).mean()
    def _sample(self, s, u, g):
        m, lv, Fm = self._o(self.ema_net, s, u)
        return m + torch.exp(0.5 * lv) * torch.randn(m.shape, generator=g) + torch.einsum("bdr,br->bd", Fm, torch.randn((len(m), self.R), generator=g))

class Flow(Base):
    name = "Flow"; sel_kw = {"steps": 20}
    def build(self): self.net = Trunk(self.ds, self.dy, self.dy, True, True)
    def loss(self, net, s, u, y, g):
        t = torch.rand(len(y), generator=g); e = torch.randn(y.shape, generator=g)
        return F.mse_loss(net(s, u, (1 - t[:, None]) * e + t[:, None] * y, t), y - e)
    def _sample(self, s, u, g, steps=50):
        y = torch.randn((len(s), self.dy), generator=g); dt = 1.0 / steps
        for i in range(steps): y = y + dt * self.ema_net(s, u, y, torch.full((len(s),), i * dt))
        return y

def cosine_abar(T=1000, s=0.008):
    t = torch.arange(T + 1) / T; f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (f / f[0]).clamp(1e-5, 1.0)[1:]
class Diff(Base):
    name = "Diffusion"; pred = "x0"; sel_kw = {"steps": 20}; T = 1000
    def build(self): self.net = Trunk(self.ds, self.dy, self.dy, True, True); self.abar = cosine_abar(self.T)
    def _x0(self, net, s, u, yt, tau):
        ab = self.abar[tau][:, None]; o = net(s, u, yt, (tau.float() + 1) / self.T)
        if self.pred == "x0": return o
        if self.pred == "eps": return (yt - (1 - ab).sqrt() * o) / ab.sqrt()
        return ab.sqrt() * yt - (1 - ab).sqrt() * o
    def loss(self, net, s, u, y, g):
        tau = torch.randint(0, self.T, (len(y),), generator=g); ab = self.abar[tau][:, None]
        e = torch.randn(y.shape, generator=g); yt = ab.sqrt() * y + (1 - ab).sqrt() * e
        o = net(s, u, yt, (tau.float() + 1) / self.T)
        tgt = {"x0": y, "eps": e, "v": ab.sqrt() * e - (1 - ab).sqrt() * y}[self.pred]
        return F.mse_loss(o, tgt)
    def _sample(self, s, u, g, steps=50):
        y = torch.randn((len(s), self.dy), generator=g); taus = torch.linspace(self.T - 1, 0, steps).round().long()
        for i, tau in enumerate(taus):
            ab = self.abar[tau]; x0 = self._x0(self.ema_net, s, u, y, torch.full((len(s),), int(tau))).clamp(-6, 6)
            if i == len(taus) - 1: return x0
            abn = self.abar[taus[i + 1]]; e = (y - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
            y = abn.sqrt() * x0 + (1 - abn).sqrt() * e
class DiffV(Diff): name = "DiffusionV"; pred = "v"
class DiffEps(Diff): name = "DiffusionEps"; pred = "eps"
class DiffSNR(Diff):
    """x0 network, SNR-weighted loss (= eps-loss weighting; see code/models.py DiffusionW)."""
    name = "DiffusionSNR"
    def loss(self, net, s, u, y, g):
        tau = torch.randint(0, self.T, (len(y),), generator=g); ab = self.abar[tau][:, None]
        e = torch.randn(y.shape, generator=g); yt = ab.sqrt() * y + (1 - ab).sqrt() * e
        o = net(s, u, yt, (tau.float() + 1) / self.T)
        return ((ab / (1 - ab)) * (o - y) ** 2).mean()

class LinGauss:
    """Linear-Gaussian baseline (GLM analogue): y = W[s, onehot(u)] + b + N(0, Sigma_full), ridge-fit in closed form."""
    name = "LinGauss"; use_state = True; best_step = 0; history = []
    def __init__(self, seed, ds, dy): self.seed, self.ds, self.dy = seed, ds, dy
    def _X(self, s, u):
        oh = np.eye(NU)[u]; return np.concatenate([s, oh], 1) if self.use_state else oh
    def fit(self, tr, val, **kw):
        X = self._X(tr[0], tr[1]); y = tr[2]; lam = 1.0
        self.W = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ y)
        r = y - X @ self.W; self.L = np.linalg.cholesky(np.cov(r.T) + 1e-6 * np.eye(self.dy)); return self
    def sample(self, s, u, K, **kw):
        m = self._X(s, u) @ self.W; rng = np.random.default_rng(self.seed + 999)
        return m[:, None] + rng.standard_normal((len(m), K, self.dy)) @ self.L.T
class ImgMean(LinGauss): name = "ImgMean(no state)"; use_state = False

MODELS = {"ImgMean": ImgMean, "LinGauss": LinGauss, "GaussMLP": GaussMLP, "GaussMLP-noState": GaussMLPNoState,
          "Flow": Flow, "Diffusion": Diff, "DiffusionV": DiffV, "DiffusionEps": DiffEps, "DiffusionSNR": DiffSNR, "LowRankGauss": LowRankGauss}
