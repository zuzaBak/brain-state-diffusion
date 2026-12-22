"""The paper's x0-prediction diffusion, plain vs linear-mean hybrid, on all 8 splits. alpha = the plain model's validation-selected value from the
3-seed sweep (not re-selected for the hybrid). Same seeds as the other models (3..7 on high/mid, 0..4 on low/high40).
Usage: python run_x0hybrid.py --mouse mouse1 --kinds high mid"""
import os, json, argparse, multiprocessing as mp
import run_residual
from confirm_std import COND
HERE = os.path.dirname(os.path.abspath(__file__))
ALPHA_X0 = (0.25, 0.25, 0.25, 0.75)          # (mouse1 high, mouse1 mid, mouse2 high, mouse2 mid)

def run(j):
    run_residual.NPZ = os.path.join(HERE, "results", "x0_npz"); return run_residual.run(j)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kinds", nargs="+", required=True); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--alphas", type=float, nargs="*", default=None, help="hybrid-only alpha sweep; results go to x0sweep_*.jsonl"); a = ap.parse_args()
    os.makedirs(os.path.join(HERE, "results", "x0_npz"), exist_ok=True); jobs = []
    for k in a.kinds:
        path = os.path.join(HERE, "results", f"x0_{a.mouse}_{k}.jsonl")
        done = {(r["hybrid"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
        al = ALPHA_X0[COND.index((a.mouse, "mid" if k == "mid" else "high"))]
        jobs += [dict(mouse=a.mouse, kind=k, model="Diffusion", hybrid=h, tag="_hyb" if h else "_plain", seed=s, alpha=al, steps=12000)
                 for s in (range(3, 8) if k in ("high", "mid") else range(5)) for h in (False, True) if (h, s) not in done]
    if a.alphas:                                        # sweep: hybrid only, skip the alpha already run above
        jobs = []
        for k in a.kinds:
            path = os.path.join(HERE, "results", f"x0sweep_{a.mouse}_{k}.jsonl")
            done = {(r["alpha"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
            used = ALPHA_X0[COND.index((a.mouse, "mid" if k == "mid" else "high"))]
            jobs += [dict(mouse=a.mouse, kind=k, model="Diffusion", hybrid=True, tag=f"_hyb_a{al}", seed=s, alpha=al, steps=12000)
                     for s in (range(3, 8) if k in ("high", "mid") else range(5)) for al in a.alphas if al != used and (al, s) not in done]
    stem = "x0sweep" if a.alphas else "x0"
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(os.path.join(HERE, "results", f"{stem}_{r['mouse']}_{r['kind']}.jsonl"), "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['kind']} alpha={r['alpha']} hybrid={r['hybrid']} s{r['seed']} miss ES {r['missing_glob']['es']:.3f} c={r['c_global']:.2f} {r['time']:.0f}s", flush=True)
