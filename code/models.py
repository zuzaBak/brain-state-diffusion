"""Four conditional generators p(y | s,u) for scalar y, all trained from scratch.
  GLM       : paper's baseline (raised-cosine tensor basis, softplus link, homoscedastic sigma)
  GaussMLP  : MLP predicting mean and log-variance directly (Gaussian NLL)
  Diffusion : x0-prediction DDPM, cosine schedule, deterministic DDIM sampler (paper's model)
  Flow      : conditional flow matching (linear path), Euler ODE sampler
The three neural models share the same trunk (4x128 SiLU MLP) for a fair comparison."""
import math, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

torch.set_num_threads(1)

_F = torch.tensor(np.geomspace(1, 27, 8), dtype=torch.float32)   # 8 freqs, 1..27 as in paper
_TF = torch.exp(-math.log(10000) * torch.arange(32) / 32)
_FLIN = torch.linspace(1, 27, 8)                 # ablation: linearly spaced frequencies
def fourier(x, F=None):                        # x: (B,2) in [0,1]
    F = _F if F is None else F
    a = 2 * math.pi * x[:, :, None] * F[None, None, :]
    return torch.cat([torch.sin(a), torch.cos(a)], -1).flatten(1)

def time_emb(t, dim=64):                       # t in [0,1]
    a = 1000 * t[:, None] * _TF[None]
    return torch.cat([torch.sin(a), torch.cos(a)], -1)

class Trunk(nn.Module):
    """in: [noisy y (optional), s, u, fourier(s,u), time-emb (optional)] -> out_dim"""
    def __init__(self, out_dim, use_y, use_t, width=128, depth=4, freq="geom"):
        super().__init__()
        self.use_y, self.use_t = use_y, use_t; self.F = _F if freq == "geom" else _FLIN
        d_in = 2 + 32 + (1 if use_y else 0) + (64 if use_t else 0)
        layers, d = [], d_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]; d = width
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)
    def forward(self, su, y=None, t=None):
        h = [su, fourier(su, self.F)]
        if self.use_y: h.append(y[:, None])
        if self.use_t: h.append(time_emb(t))
        return self.net(torch.cat(h, -1))

# ---------------------------------------------------------------- base
class Base:
    sel_kw = {}
    def __init__(self, seed):
        self.seed = seed
    def _prep(self, su, y):
        self.ym, self.ys = float(y.mean()), float(y.std())
        return (torch.tensor(su, dtype=torch.float32),
                torch.tensor((y - self.ym) / self.ys, dtype=torch.float32))
    def fit(self, su, y, steps=30000, bs=128, lr=1e-3, wd=1e-4, ema=0.999, val=None, val_every=500, crit=None, use_sched=True):
        torch.manual_seed(self.seed); np.random.seed(self.seed)
        su, y = self._prep(su, y)
        self.build()
        params = list(self.net.parameters())
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100) if use_sched else None
        self.ema_net = copy.deepcopy(self.net); ema_p = list(self.ema_net.parameters())
        g = torch.Generator().manual_seed(self.seed)
        hist, best = [], (float("inf"), None)
        if val is not None:                      # validation = held-out OBSERVED data only (no missing-region info)
            vsu0, vy0 = self._prep_val(*val); vsu, vy = vsu0.repeat(8, 1), vy0.repeat(8)
            KC = 32; vsu_c = vsu0.repeat_interleave(KC, 0)
        for it in range(steps):
            idx = torch.randint(0, len(y), (bs,), generator=g)
            loss = self.loss(self.net, su[idx], y[idx], g)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            if sched is not None: sched.step()
            with torch.no_grad():
                torch._foreach_mul_(ema_p, ema); torch._foreach_add_(ema_p, params, alpha=1 - ema)
            if val is not None and ((it + 1) % val_every == 0):
                with torch.no_grad():
                    vloss = float(self.loss(self.ema_net, vsu, vy, torch.Generator().manual_seed(1234)))
                    # checkpoint criterion: CRPS of generated samples on held-out OBSERVED responses
                    if crit is not None: crps = float(crit(self))   # custom checkpoint criterion (e.g. paper's missing-cell KL)
                    else:
                        gs = torch.Generator().manual_seed(4321)
                        xs = self._sample(vsu_c, gs, **self.sel_kw).reshape(-1, KC)
                        crps = float((xs - vy0[:, None]).abs().mean() - 0.5 * (xs[:, :, None] - xs[:, None, :]).abs().mean())
                hist.append((it + 1, float(loss.detach()), vloss, crps))
                if crps < best[0]:
                    best = (crps, copy.deepcopy(self.ema_net.state_dict()), it + 1)
        if best[1] is not None:
            self.ema_net.load_state_dict(best[1]); self.best_step = best[2]
        else:
            self.best_step = steps
        self.history = hist
        return self
    def _prep_val(self, su, y):
        return (torch.tensor(su, dtype=torch.float32),
                torch.tensor((y - self.ym) / self.ys, dtype=torch.float32))
    @torch.no_grad()
    def sample(self, pts, K, **kw):
        """pts (N,2) -> (N,K) samples in original response units."""
        su = torch.tensor(np.repeat(pts, K, axis=0), dtype=torch.float32)
        g = torch.Generator().manual_seed(self.seed + 999)
        out = []
        for i in range(0, len(su), 65536):
            out.append(self._sample(su[i:i + 65536], g, **kw))
        y = torch.cat(out).numpy().reshape(len(pts), K)
        return y * self.ys + self.ym

# ---------------------------------------------------------------- GaussMLP
class GaussMLP(Base):
    name = "GaussMLP"
    def build(self): self.net = Trunk(2, False, False)
    def loss(self, net, su, y, g):
        o = net(su); m, lv = o[:, 0], o[:, 1].clamp(-10, 5)
        return (0.5 * (lv + (y - m) ** 2 * torch.exp(-lv))).mean()
    def _sample(self, su, g):
        o = self.ema_net(su); m, lv = o[:, 0], o[:, 1].clamp(-10, 5)
        return m + torch.exp(0.5 * lv) * torch.randn(len(su), generator=g)

# ---------------------------------------------------------------- Diffusion
def linear_abar(T=1000, b0=1e-4, b1=0.02):               # DDPM linear beta schedule (ablation)
    return torch.cumprod(1 - torch.linspace(b0, b1, T), 0)
def make_abar(kind, T=1000): return linear_abar(T) if kind == "linear" else cosine_abar(T)
def cosine_abar(T=1000, s=0.008):
    t = torch.arange(T + 1) / T
    f = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    ab = (f / f[0]).clamp(1e-5, 1.0)
    return ab[1:]                                         # abar_1..abar_T

class Diffusion(Base):
    name = "Diffusion"; sel_kw = {"steps": 20}
    T = 1000
    width, depth = 128, 4                          # trunk size (capacity ablation)
    sched = "cosine"                               # noise schedule (ablation: "linear")
    eta, clip, freq = 0.0, 6.0, "geom"            # DDIM eta, x0 clip, Fourier spacing (paper leaves these unspecified; defaults = our original setup)
    def build(self):
        self.net = Trunk(1, True, True, width=self.width, depth=self.depth, freq=self.freq); self.abar = make_abar(self.sched, self.T)
    def loss(self, net, su, y, g):
        tau = torch.randint(0, self.T, (len(y),), generator=g)
        ab = self.abar[tau]; eps = torch.randn(len(y), generator=g)
        yt = ab.sqrt() * y + (1 - ab).sqrt() * eps
        x0 = net(su, yt, (tau.float() + 1) / self.T)[:, 0]
        return F.mse_loss(x0, y)                            # x0-prediction (paper Eq. 6)
    def _sample(self, su, g, steps=50):
        n = len(su); y = torch.randn(n, generator=g)
        taus = torch.linspace(self.T - 1, 0, steps).round().long()
        for i, tau in enumerate(taus):
            ab = self.abar[tau]
            x0 = self.ema_net(su, y, torch.full((n,), (tau.item() + 1) / self.T))[:, 0]
            if self.clip is not None: x0 = x0.clamp(-self.clip, self.clip)
            if i == len(taus) - 1: y = x0; break
            ab_n = self.abar[taus[i + 1]]
            eps = (y - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
            if self.eta == 0.0: y = ab_n.sqrt() * x0 + (1 - ab_n).sqrt() * eps    # DDIM, eta=0
            else:
                sg = self.eta * ((1 - ab_n) / (1 - ab)).sqrt() * (1 - ab / ab_n).clamp_min(0).sqrt()
                y = ab_n.sqrt() * x0 + (1 - ab_n - sg ** 2).clamp_min(0).sqrt() * eps + sg * torch.randn(n, generator=g)
        return y

# ---------------------------------------------------------------- Flow matching
class Flow(Base):
    name = "Flow"; sel_kw = {"steps": 20}
    def build(self): self.net = Trunk(1, True, True)
    def loss(self, net, su, y, g):
        t = torch.rand(len(y), generator=g); eps = torch.randn(len(y), generator=g)
        yt = (1 - t) * eps + t * y                          # linear (rectified) path noise->data
        v = net(su, yt, t)[:, 0]
        return F.mse_loss(v, y - eps)
    def _sample(self, su, g, steps=50):
        n = len(su); y = torch.randn(n, generator=g); dt = 1.0 / steps
        for i in range(steps):                              # Euler
            t = torch.full((n,), i * dt)
            y = y + dt * self.ema_net(su, y, t)[:, 0]
        return y

# ---------------------------------------------------------------- GLM baseline
def raised_cosine(x, n=16):
    c = torch.linspace(0, 1, n); w = 1.0 / (n - 1)
    return 0.5 * (1 + torch.cos(((x[:, None] - c[None]) / (2 * w) * math.pi).clamp(-math.pi, math.pi)))

class GLMNet(nn.Module):
    def __init__(self, nb=16):
        super().__init__()
        self.nb = nb
        self.beta = nn.Parameter(torch.zeros(1)); self.ws = nn.Parameter(torch.zeros(nb))
        self.wu = nn.Parameter(torch.zeros(nb)); self.W = nn.Parameter(torch.zeros(nb, nb))
        self.b = nn.Parameter(torch.tensor(-math.log(2.0))); self.alpha = nn.Parameter(torch.ones(1))
        self.logvar = nn.Parameter(torch.zeros(1))
    def mean(self, su):
        ps, pu = raised_cosine(su[:, 0], self.nb), raised_cosine(su[:, 1], self.nb)
        eta = self.beta + ps @ self.ws + pu @ self.wu + ((ps @ self.W) * pu).sum(1)
        return self.b + self.alpha * F.softplus(eta)

class GLM(Base):
    name = "GLM"
    def build(self): self.net = GLMNet()
    def loss(self, net, su, y, g):
        m = net.mean(su); lv = net.logvar
        return (0.5 * (lv + (y - m) ** 2 * torch.exp(-lv))).mean()
    def fit(self, su, y, steps=15000, **kw):               # paper: 15k steps, Adam 1e-3, no reg
        kw.setdefault("wd", 0.0); kw.setdefault("lr", 1e-3)
        return super().fit(su, y, steps=steps, **kw)
    def _sample(self, su, g):
        return self.ema_net.mean(su) + torch.exp(0.5 * self.ema_net.logvar) * torch.randn(len(su), generator=g)

MODELS = {"GLM": GLM, "GaussMLP": GaussMLP, "Diffusion": Diffusion, "Flow": Flow}

# ---------------------------------------------------------------- Diffusion variants (extension: fix for under-dispersion)
class DiffusionPred(Diffusion):
    """Same trunk/schedule/DDIM sampler as Diffusion, but the network target is selectable:
    pred='x0' (paper), 'eps', or 'v' (v = sqrt(abar)*eps - sqrt(1-abar)*y). Sampler converts everything to x0."""
    pred = "v"
    def _x0(self, net, su, yt, tau_idx):
        ab = self.abar[tau_idx]; out = net(su, yt, (tau_idx.float() + 1) / self.T)[:, 0]
        if self.pred == "x0": return out
        if self.pred == "eps": return (yt - (1 - ab).sqrt() * out) / ab.sqrt()
        return ab.sqrt() * yt - (1 - ab).sqrt() * out            # v
    def loss(self, net, su, y, g):
        tau = torch.randint(0, self.T, (len(y),), generator=g)
        ab = self.abar[tau]; eps = torch.randn(len(y), generator=g)
        yt = ab.sqrt() * y + (1 - ab).sqrt() * eps
        out = net(su, yt, (tau.float() + 1) / self.T)[:, 0]
        tgt = {"x0": y, "eps": eps, "v": ab.sqrt() * eps - (1 - ab).sqrt() * y}[self.pred]
        return F.mse_loss(out, tgt)
    def _sample(self, su, g, steps=50):
        n = len(su); y = torch.randn(n, generator=g)
        taus = torch.linspace(self.T - 1, 0, steps).round().long()
        for i, tau in enumerate(taus):
            ab = self.abar[tau]
            x0 = self._x0(self.ema_net, su, y, torch.full((n,), int(tau))).clamp(-6, 6)
            if i == len(taus) - 1: y = x0; break
            ab_n = self.abar[taus[i + 1]]
            eps = (y - ab.sqrt() * x0) / (1 - ab).sqrt().clamp_min(1e-4)
            y = ab_n.sqrt() * x0 + (1 - ab_n).sqrt() * eps
        return y
class DiffusionW(DiffusionPred):
    """x0-prediction (paper target) with an SNR-dependent loss weight. Weighting the x0-MSE by SNR reproduces the eps-prediction loss, by 1+SNR the v-prediction loss;
    this isolates the loss weighting from the network parameterisation. wmode: 'snr', 'snr1' (=1+SNR), 'minsnr5' (min(SNR,5), Hang et al. 2023)."""
    name = "DiffusionW"; pred = "x0"; wmode = "snr"
    def loss(self, net, su, y, g):
        tau = torch.randint(0, self.T, (len(y),), generator=g)
        ab = self.abar[tau]; eps = torch.randn(len(y), generator=g)
        yt = ab.sqrt() * y + (1 - ab).sqrt() * eps
        out = net(su, yt, (tau.float() + 1) / self.T)[:, 0]
        snr = ab / (1 - ab); w = {"snr": snr, "snr1": snr + 1, "minsnr5": snr.clamp(max=5.0)}[self.wmode]
        return (w * (out - y) ** 2).mean()
class DiffusionV(DiffusionPred):   name = "DiffusionV";   pred = "v"
class DiffusionEps(DiffusionPred): name = "DiffusionEps"; pred = "eps"
class DiffusionSNR(DiffusionW): name = "DiffusionSNR"; wmode = "snr"      # x0 network, SNR-weighted loss (= eps-loss weighting)
MODELS.update({"DiffusionV": DiffusionV, "DiffusionEps": DiffusionEps, "DiffusionSNR": DiffusionSNR})
