"""Fresh test of the linear-mean hybrid on held-out state ranges never used for any earlier choice: low (0-25th pct) and high40 (60-100th pct).
Everything fixed in advance: same three models, plain vs hybrid, alpha = the mouse's `high` value from confirm_std, seeds 0..4, 12k steps.
Usage: python run_newsplit.py --mouse mouse1 --kind low"""
import os, json, argparse, multiprocessing as mp
import run_residual
from confirm_std import ALPHA, COND
HERE = os.path.dirname(os.path.abspath(__file__))

def run(j):
    run_residual.NPZ = os.path.join(HERE, "results", "newsplit_npz"); return run_residual.run(j)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--mouse", required=True); ap.add_argument("--kind", required=True, choices=["low", "high40"]); ap.add_argument("--workers", type=int, default=4); a = ap.parse_args()
    i = COND.index((a.mouse, "high")); os.makedirs(os.path.join(HERE, "results", "newsplit_npz"), exist_ok=True)
    path = os.path.join(HERE, "results", f"newsplit_{a.mouse}_{a.kind}.jsonl")
    done = {(r["model"], r["hybrid"], r["seed"]) for r in map(json.loads, open(path))} if os.path.exists(path) else set()
    jobs = [dict(mouse=a.mouse, kind=a.kind, model=m, hybrid=h, tag="_hyb" if h else "_plain", seed=s, alpha=ALPHA[m][i], steps=12000)
            for s in range(5) for m in ("GaussMLP", "Flow", "DiffusionV") for h in (False, True) if (m, h, s) not in done]
    print(len(jobs), "jobs", flush=True)
    with mp.get_context("spawn").Pool(a.workers) as p:
        for n, r in enumerate(p.imap_unordered(run, jobs), 1):
            open(path, "a").write(json.dumps(r) + "\n")
            print(f"[{n}/{len(jobs)}] {r['model']} hybrid={r['hybrid']} s{r['seed']} miss ES {r['missing_glob']['es']:.3f} {r['time']:.0f}s", flush=True)
