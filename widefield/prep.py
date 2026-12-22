"""Preprocess DANDI 002040 (widefield V1, mouse1) -> small arrays.
Per trial: pre = mean of last 5 pre-stimulus frames, evo = mean of frames 22-27 (late response) - pre, both 4x4-pooled to 24x24.
PCA is fit on the TRAIN file only. state s = top-DS PCs of pre; response y = top-DY PCs of evo; u = image id (0..77)."""
import os, sys, numpy as np
sys.path.append("/scratch/zab2006/widefield_002040/lib")
import h5py
D = os.environ.get("WF_DATA", "/scratch/zab2006/widefield_002040")
DS, DY = 4, 6
def load(split, mouse="mouse1"):
    f = h5py.File(f"{D}/{mouse}_{split}.nwb"); m = f["processing/ophys/trial_movies"]
    X = m["calcium_movie"]; pre, evo = [], []
    for i in range(0, X.shape[0], 100):
        x = X[i:i + 100]
        p = x[:, 15:20].mean(1); e = x[:, 22:28].mean(1) - p
        pool = lambda a: a.reshape(len(a), 24, 4, 24, 4).mean((2, 4))
        pre.append(pool(p)); evo.append(pool(e))
    return np.concatenate(pre).reshape(-1, 576), np.concatenate(evo).reshape(-1, 576), m["image_id"][:].astype(int)
def main(mouse="mouse1", dy="6", white="1"):
    DY = int(dy); white = white == "1"; tag = "" if (DY == 6 and white) else f"_dy{DY}" + ("" if white else "_raw")
    S = {k: load(k, mouse) for k in ("train", "val", "test")}
    def pca(A, k):
        mu = A.mean(0); U, sv, Vt = np.linalg.svd(A - mu, full_matrices=False)
        return mu, Vt[:k], sv[:k] ** 2 / (len(A) - 1), (sv ** 2).sum() / (len(A) - 1)
    ms, Vs, vs, tot_s = pca(S["train"][0], DS); my, Vy, vy, tot_y = pca(S["train"][1], DY)
    print("state PCs var frac", (vs / tot_s).round(3), "| response PCs var frac", (vy / tot_y).round(3))
    out = {}
    for k, (p, e, i) in S.items():
        out[f"{k}_s"] = (p - ms) @ Vs.T / np.sqrt(vs); out[f"{k}_y"] = (e - my) @ Vy.T / (np.sqrt(vy) if white else np.sqrt(vy[0])); out[f"{k}_u"] = i
        print(k, len(i), "trials")
    np.savez_compressed(f"{D}/{mouse}_proc{tag}.npz", **out); print("saved", f"{mouse}_proc{tag}.npz")
if __name__ == "__main__": main(*sys.argv[1:])
