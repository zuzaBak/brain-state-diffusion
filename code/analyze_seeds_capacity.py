import os, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = f"{R}/results/paper_fig2_v2"
def load(n, S=range(20)): return [np.load(f"{P}/{n}_seed{s}.npz") for s in S if os.path.exists(f"{P}/{n}_seed{s}.npz")]
def stat(r, k, miss): return float(r[k][r["miss"] if miss else ~r["miss"]].mean())
def cell(rs, k, miss): v = np.array([stat(r, k, miss) for r in rs]); return f"{v.mean():.3f} ± {v.std(ddof=1)/np.sqrt(len(v)) if len(v) > 1 else 0:.3f}"
hdr = ["| model | n | D obs | D miss | E obs | E miss | miss KL |", "|---|---|---|---|---|---|---|"]
row = lambda lab, rs: f"| {lab} | {len(rs)} | " + " | ".join(cell(rs, k, m) for k, m in (("mean_err", 0), ("mean_err", 1), ("std_err", 0), ("std_err", 1), ("kl", 1))) + " |"
out = ["## Main Fig. 2 comparison, 10 seeds (mean ± s.e.m. over seeds)", "", "| paper BrainStateDiff | - | 0.047 | 0.104 | 0.052 | 0.063 | - |", "| paper GLM | - | 0.047 | 0.328 | 0.129 | 0.223 | - |"]
out = out[:2] + hdr + out[2:]
for n, lab in (("Diffusion", "x0 (paper loss)"), ("x0_w_snr", "x0, SNR-weighted"), ("x0_w_snr1", "x0, (1+SNR)-weighted"), ("DiffusionEps", "eps"), ("DiffusionV", "v"), ("GLM", "GLM (ckpt by missing KL)"), ("glm_final", "GLM (final ckpt)")):
    rs = load(n)
    if rs: out.append(row(lab, rs))
out += ["", "Paired differences over seeds (missing region; negative = first better), mean ± s.e.m. [n]:", "", "| comparison | D miss | E miss | KL |", "|---|---|---|---|"]
for a, b, lab in (("x0_w_snr", "Diffusion", "x0-SNR vs x0"), ("x0_w_snr", "DiffusionEps", "x0-SNR vs eps"), ("x0_w_snr", "DiffusionV", "x0-SNR vs v"), ("x0_w_snr", "GLM", "x0-SNR vs GLM(ckpt)"), ("x0_w_snr", "glm_final", "x0-SNR vs GLM(final)"), ("DiffusionEps", "DiffusionV", "eps vs v")):
    A, B = load(a), load(b); n = min(len(A), len(B)); cells_ = []
    for k in ("mean_err", "std_err", "kl"):
        d = np.array([stat(A[i], k, 1) - stat(B[i], k, 1) for i in range(n)]); cells_.append(f"{d.mean():+.3f} ± {d.std(ddof=1)/np.sqrt(n):.3f}")
    out.append(f"| {lab} [{n}] | " + " | ".join(cells_) + " |")
out += ["", "## Capacity (trunk width; default 128), 3 seeds", ""] + hdr
for m, ml in (("x0", "x0 (paper loss)"), ("snr", "x0, SNR-weighted"), ("V", "v")):
    for w in (32, 64, 128, 256):
        rs = load({"x0": ("Diffusion" if w == 128 else f"cap_x0_w{w}"), "snr": ("x0_w_snr" if w == 128 else f"cap_snr_w{w}"), "V": ("DiffusionV" if w == 128 else f"cap_V_w{w}")}[m], range(3))
        if rs: out.append(row(f"{ml}, width {w}", rs))
open(f"{R}/results/fig2_seeds10_capacity.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
