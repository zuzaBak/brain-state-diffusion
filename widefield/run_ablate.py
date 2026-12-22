"""Why does the hybrid help? GaussMLP only, 5 seeds, all 8 splits. Two variants next to the existing plain and linear-mean hybrid runs:
  imgres  : residuals from the per-image mean (no state term) - is it the linear STATE dependence that matters?
  linskip : linear path s,onehot(u) -> mean trained jointly with the network - is the separate closed-form stage needed?
  resnostate : LinGauss mean, residual network without the state input (added after the first two)
Usage: python run_ablate.py --mouse mouse1 --kind low"""
import os, json, argparse, multiprocessing as mp
import torch, torch.nn as nn, torch.nn.functional as F
import wf_models as W
import run_residual
from confirm_std import ALPHA, COND
HERE = os.path.dirname(os.path.abspath(__file__))

class SkipNet(nn.Module):
    def __init__(self, trunk, ds, dy):
        super().__init__(); self.trunk, self.dy = trunk, dy; self.lin = nn.Linear(ds + W.NU, dy)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)
    def forward(self, s, u):
        o = self.trunk(s, u); m = o[:, :self.dy] + self.lin(torch.cat([s, F.one_hot(u, W.NU).float()], -1))
        return torch.cat([m, o[:, self.dy:]], -1)
class LinSkip(W.GaussMLP):
    def build(self): self.net = SkipNet(W.Trunk(self.ds, self.dy, 2 * self.dy, False, False), self.ds, self.dy)
W.MODELS["GaussMLP-linskip"] = LinSkip

def run(j):
    run_residual.NPZ = os.path.join(HERE, "results", "ablate_npz"); return run_residual.run(j)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True, choices=["high", "mid", "low", "high40"]); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    al = ALPHA["GaussMLP"][COND.index((a.mouse, "mid" if a.kind == "mid" else "high"))]; os.makedirs(os.path.join(HERE, "results", "ablate_npz"), exist_ok=True)
    path = os.path.join(HERE, "results", f"ablate_{a.mouse}_{a.kind}.jsonl")
    done = {(r["tag"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    cfg = [("GaussMLP", "_imgres", dict(hybrid=True, base="img")), ("GaussMLP-linskip", "_linskip", dict(hybrid=False)),
           ("GaussMLP-noState", "_resnostate", dict(hybrid=True))]     # LinGauss mean + residual net that never sees the state
    # plain and linear-mean hybrid on high / mid have seeds 3..12 elsewhere; use the same seeds there, 0..4 on low / high40
    seeds = range(3, 8) if a.kind in ("high", "mid") else range(5)
    jobs = [dict(mouse=a.mouse, kind=a.kind, model=m, tag=t, seed=s, alpha=al, steps=12000, **kw) for s in seeds for m, t, kw in cfg if (t, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['tag']} s{r['seed']} miss ES {r['missing_glob']['es']:.3f} {r['time']:.0f}s", flush=True)
