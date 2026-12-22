"""Spatiotemporal preprocessing (closer to the paper's setting than prep.py): response = ALL 8 response frames (20-27) minus the pre-stimulus mean, each 4x4-pooled to 24x24
-> 8 x 576 = 4608 values per trial; PCA(DY) fit on TRAIN only, kept RAW (scaled by the first PC's std only) so L2 distance in PC space = L2 distance in the pooled movie.
State = top-DS PCs (whitened) of the pre-stimulus mean frame (24x24).  Usage: python prep_st.py mouse1 128 16  -> {mouse}_proc_st{DY}.npz"""
import os, sys; sys.path.append("/scratch/zab2006/widefield_002040/lib")
import numpy as np, h5py
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040")
def load(split, mouse):
    m = h5py.File(f"{D}/{mouse}_{split}.nwb")["processing/ophys/trial_movies"]; X = m["calcium_movie"]; pre, evo = [], []
    pool = lambda a: a.reshape(a.shape[:-2] + (24, 4, 24, 4)).mean((-3, -1))
    for i in range(0, X.shape[0], 50):
        x = np.asarray(X[i:i + 50], dtype=np.float32); p = x[:, 15:20].mean(1)
        pre.append(pool(p).reshape(len(x), -1)); evo.append(pool(x[:, 20:28] - p[:, None]).reshape(len(x), -1))
    return np.concatenate(pre), np.concatenate(evo), m["image_id"][:].astype(int)
def main(mouse="mouse1", dy="128", ds="16"):
    DY, DS = int(dy), int(ds); S = {k: load(k, mouse) for k in ("train", "val", "test")}
    def pca(A, k):
        mu = A.mean(0); U, sv, Vt = np.linalg.svd(A - mu, full_matrices=False); return mu, Vt[:k], sv[:k] ** 2 / (len(A) - 1), (sv ** 2).sum() / (len(A) - 1)
    ms, Vs, vs, ts = pca(S["train"][0], DS); my, Vy, vy, ty = pca(S["train"][1], DY)
    print(mouse, "state var frac (top4)", (vs / ts)[:4].round(3), "sum", (vs / ts).sum().round(3), "| response: top4", (vy / ty)[:4].round(3), f"top{DY} sum", (vy / ty).sum().round(3), flush=True)
    out = {}
    for k, (p, e, i) in S.items():
        out[f"{k}_s"] = (p - ms) @ Vs.T / np.sqrt(vs); out[f"{k}_y"] = (e - my) @ Vy.T / np.sqrt(vy[0]); out[f"{k}_u"] = i
    np.savez_compressed(f"{D}/{mouse}_proc_st{DY}.npz", **out); print("saved", mouse, {k: v.shape for k, v in out.items() if k.startswith("train")}, flush=True)
if __name__ == "__main__": main(*sys.argv[1:])
