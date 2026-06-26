"""
Novel cross-generator detector: frozen CLIP+DINOv2 ensemble with Generator-Direction
Removal (GDR) and an optional one-class floor. Ablated against the CLIP-probe baseline
on both the 3-seen and leave-one-out protocols. Goal: beat 0.917 / 0.960.

Run: python bench/novel_method.py   ->  bench/results_novel.json
"""
import os, sys, json, pathlib
import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

_T = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
rng = np.random.default_rng(42)

clip = np.load(_T.parent / "clip_features.npz", allow_pickle=True)
dino = np.load(_T.parent / "dino_features.npz", allow_pickle=True)
group = np.array([str(g) for g in clip["groups"]])
assert list(group) == [str(g) for g in dino["groups"]], "alignment mismatch"
CLIP = clip["X"].astype(np.float64); DINO = dino["X"].astype(np.float64)
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN3 = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]

def feat(which):
    if which == "clip": return CLIP
    if which == "dino": return DINO
    return np.concatenate([CLIP, DINO], axis=1)

def gdr_projector(X, fake_idx, fake_gen, n_dirs):
    """Remove top inter-generator directions (mean differences between training generators)."""
    means = []
    for g in sorted(set(fake_gen)):
        means.append(X[fake_idx[fake_gen == g]].mean(0))
    means = np.array(means)
    if len(means) < 2 or n_dirs < 1:
        return np.eye(X.shape[1])
    M = means - means.mean(0)
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt[:min(n_dirs, len(means)-1)]
    return np.eye(X.shape[1]) - V.T @ V

def run_protocol(seen, X, use_gdr, use_oc):
    ridx = np.where(group == "real")[0]; rng2 = np.random.default_rng(42); rng2.shuffle(ridx)
    kb = int(len(ridx)*0.6); bank_r, test_r = ridx[:kb], ridx[kb:]
    seen_tr_idx, seen_tr_gen = [], []
    for g in seen:
        gi = np.where(group == g)[0]; rng2.shuffle(gi); k = int(len(gi)*0.6)
        seen_tr_idx += list(gi[:k]); seen_tr_gen += [g]*k
    seen_tr_idx = np.array(seen_tr_idx); seen_tr_gen = np.array(seen_tr_gen)
    tr_idx = np.concatenate([bank_r, seen_tr_idx]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr_idx))])
    P = gdr_projector(X, seen_tr_idx, seen_tr_gen, n_dirs=min(len(seen)-1, 8)) if use_gdr else np.eye(X.shape[1])
    Xp = X @ P
    disc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced")).fit(Xp[tr_idx], ytr)
    md = disc.predict_proba(Xp[bank_r])[:, 1]; mdm, mds = md.mean(), md.std()+1e-8
    if use_oc:
        lw = LedoitWolf().fit(X[bank_r]); mean = X[bank_r].mean(0); prec = lw.precision_.astype(np.float64)
        oc_b = np.einsum("ij,jk,ik->i", X[bank_r]-mean, prec, X[bank_r]-mean); ocm, ocs = oc_b.mean(), oc_b.std()+1e-8
    unseen = [g for g in gens if g not in seen]
    aucs = []
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        s = (disc.predict_proba(Xp[te])[:, 1]-mdm)/mds
        if use_oc:
            ocs_ = (np.einsum("ij,jk,ik->i", X[te]-mean, prec, X[te]-mean)-ocm)/ocs
            s = np.maximum(s, ocs_)
        aucs.append(roc_auc_score(y, s))
    boot = [np.mean(rng.choice(aucs, len(aucs), replace=True)) for _ in range(2000)]
    return {"mean": round(float(np.mean(aucs)), 4), "ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)], "worst": round(float(min(aucs)), 4)}

LOO_SEEN = None  # LOO handled by averaging held-one-out below
def run_loo(X, use_gdr, use_oc):
    # train on 13 gens, test on held-out; average over 14
    res = []
    for held in gens:
        seen = [g for g in gens if g != held]
        r = run_protocol(seen, X, use_gdr, use_oc)
        # run_protocol computes over all 'unseen' = [held]; mean = that gen's AUC
        res.append(r["mean"])
    boot = [np.mean(rng.choice(res, len(res), replace=True)) for _ in range(2000)]
    return {"mean": round(float(np.mean(res)), 4), "ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)], "worst": round(float(min(res)), 4)}

out = {"baseline_clip_probe": {"3seen": 0.917, "loo": 0.960}, "ablations": {}}
configs = [("CLIP only", "clip", False, False),
           ("DINOv2 only", "dino", False, False),
           ("CLIP+DINOv2", "both", False, False),
           ("CLIP+DINOv2 +GDR", "both", True, False),
           ("CLIP+DINOv2 +GDR +one-class floor", "both", True, True)]
for name, fk, gdr, oc in configs:
    X = feat(fk)
    r3 = run_protocol(SEEN3, X, gdr, oc)
    rl = run_loo(X, gdr, oc)
    out["ablations"][name] = {"3seen": r3, "loo": rl}
    print(f"[{name}] 3seen={r3['mean']} {r3['ci']} (worst {r3['worst']}) | LOO={rl['mean']} {rl['ci']} (worst {rl['worst']})", flush=True)

(_T.parent / "results_novel.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_novel.json", flush=True)
