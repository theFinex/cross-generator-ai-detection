"""
RealCLIP-kNN: one-class cross-generator AI-image detector.

Model the REAL-image manifold in frozen CLIP feature space; score an image by how
far OFF the real manifold it sits (Ledoit-Wolf Mahalanobis + local kNN to real bank).
It never sees any fake during fitting -> every generator is 'unseen' by construction,
and a one-class score cannot sign-invert (structurally prevents the SD2<0.5 collapse).

Compares against the supervised ResNet18 cross-gen baseline (mean unseen 0.715, SD2 0.316).
Run: python bench/realclip_knn.py
Writes bench/results_realclip.json + caches CLIP features.
"""
import sys, os, json, pathlib, time
_THIS = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
CACHE = _THIS.parent / "clip_features.npz"

import numpy as np
from PIL import Image
import torch
from sklearn.covariance import LedoitWolf
from sklearn.metrics import roc_auc_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(42)


def extract_features():
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True)
        return d["X"], [str(s) for s in d["groups"]]
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    model = model.to(dev).eval()
    X, groups = [], []
    buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
    for b in buckets:
        files = sorted((DATA/b).glob("*.png"))
        feats = []
        batch = []
        for i, f in enumerate(files):
            batch.append(preprocess(Image.open(f).convert("RGB")))
            if len(batch) == 64 or i == len(files)-1:
                with torch.no_grad():
                    x = torch.stack(batch).to(dev)
                    e = model.encode_image(x)
                    e = e / e.norm(dim=-1, keepdim=True)
                feats.append(e.cpu().numpy()); batch = []
        feats = np.concatenate(feats)
        X.append(feats); groups += [b]*len(feats)
        print(f"  {b}: {len(feats)} feats", flush=True)
    X = np.concatenate(X).astype(np.float32); groups = np.array(groups)
    np.savez(CACHE, X=X, groups=groups)
    return X, [str(g) for g in groups]


def main():
    t0 = time.perf_counter()
    X, groups = extract_features()
    groups = np.array(groups)
    print(f"features: {X.shape} ({time.perf_counter()-t0:.0f}s)", flush=True)

    real_mask = groups == "real"
    real_idx = np.where(real_mask)[0]
    rng.shuffle(real_idx)
    k_bank = int(len(real_idx)*0.6)
    bank_idx = real_idx[:k_bank]           # real manifold model
    test_real_idx = real_idx[k_bank:]      # held-out reals for evaluation
    bank = X[bank_idx]

    # one-class real-manifold model
    lw = LedoitWolf().fit(bank)
    mean = bank.mean(0)
    prec = lw.precision_.astype(np.float32)

    def maha(Z):
        d = Z - mean
        return np.einsum("ij,jk,ik->i", d, prec, d)   # squared Mahalanobis

    def knn_dist(Z, k=10):
        # mean distance to k nearest real-bank embeddings (cosine on L2-normed = 2-2cos)
        sims = Z @ bank.T
        nn = np.sort(sims, axis=1)[:, -k:]      # top-k similarities
        return 1.0 - nn.mean(1)                 # higher = farther from reals

    gens = sorted([g for g in set(groups) if g.startswith("fake__")])
    scorers = {"mahalanobis": maha, "knn": knn_dist,
               "combo": lambda Z: _z(maha(Z)) + _z(knn_dist(Z))}

    results = {}
    for sname, sfn in scorers.items():
        per_gen = {}
        for g in gens:
            gi = np.where(groups == g)[0]
            Z = np.concatenate([X[test_real_idx], X[gi]])
            y = np.concatenate([np.zeros(len(test_real_idx)), np.ones(len(gi))])
            sc = sfn(Z)
            per_gen[g.replace("fake__", "")] = round(float(roc_auc_score(y, sc)), 4)
        mean_auc = round(float(np.mean(list(per_gen.values()))), 4)
        worst = min(per_gen.values())
        results[sname] = {"per_generator": per_gen, "mean_auc": mean_auc, "worst_auc": worst}
        print(f"\n[{sname}] mean AUC={mean_auc:.4f}  worst={worst:.4f}", flush=True)
        for g, a in sorted(per_gen.items(), key=lambda x: x[1]):
            print(f"    {g:22s} {a:.4f}", flush=True)

    out = {"method": "RealCLIP-kNN (one-class, ViT-L/14 OpenAI CLIP)",
           "n_real_bank": int(k_bank), "n_test_real": int(len(test_real_idx)),
           "baseline_resnet18_crossgen": {"mean_unseen_auc": 0.715, "sd2_auc": 0.316},
           "results": results}
    (_THIS.parent / "results_realclip.json").write_text(json.dumps(out, indent=2))
    print("\nsaved -> bench/results_realclip.json")


def _z(v):
    return (v - v.mean()) / (v.std() + 1e-8)


if __name__ == "__main__":
    main()
