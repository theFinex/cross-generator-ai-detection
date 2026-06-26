"""
Novel method v2: ensemble the frozen-CLIP probe with the reconstruction cue, to try
to beat CLIP-alone where it is weak (DALL-E 2, SD2). Tests mean / max / learned-meta
fusion on 3-seen and LOO. Goal: beat 0.917 / 0.961.
Run: python bench/novel_v2.py  -> bench/results_novel_v2.json
"""
import os, json, pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

_T = pathlib.Path(__file__).resolve()
clip = np.load(_T.parent / "clip_features.npz", allow_pickle=True)
rec = np.load(_T.parent / "recon_scores.npz", allow_pickle=True)
group = np.array([str(g) for g in clip["groups"]])
assert list(group) == [str(g) for g in rec["groups"]]
CLIP = clip["X"].astype(np.float64); RECON = (-rec["err"]).astype(np.float64)  # higher=fake
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN3 = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]
rng = np.random.default_rng(42)

def z(v, ref): return (v - ref.mean()) / (ref.std() + 1e-8)

def eval_seen(seen):
    rng2 = np.random.default_rng(42); ridx = np.where(group == "real")[0]; rng2.shuffle(ridx)
    kb = int(len(ridx)*0.6); bank_r, test_r = ridx[:kb], ridx[kb:]
    str_idx = []
    for g in seen:
        gi = np.where(group == g)[0]; rng2.shuffle(gi); str_idx += list(gi[:int(len(gi)*0.6)])
    str_idx = np.array(str_idx)
    tr = np.concatenate([bank_r, str_idx]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(str_idx))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(CLIP[tr], ytr)
    cp = clf.predict_proba(CLIP)[:, 1]
    czb, rzb = cp[bank_r], RECON[bank_r]
    # meta logistic on [clip, recon] trained on seen train
    meta = LogisticRegression(max_iter=2000, class_weight="balanced").fit(
        np.c_[z(cp[tr], czb), z(RECON[tr], rzb)], ytr)
    unseen = [g for g in gens if g not in seen]
    res = {"clip": [], "recon": [], "mean": [], "max": [], "meta": []}
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        cz = z(cp[te], czb); rz = z(RECON[te], rzb)
        res["clip"].append(roc_auc_score(y, cz)); res["recon"].append(roc_auc_score(y, rz))
        res["mean"].append(roc_auc_score(y, cz + rz)); res["max"].append(roc_auc_score(y, np.maximum(cz, rz)))
        res["meta"].append(roc_auc_score(y, meta.predict_proba(np.c_[cz, rz])[:, 1]))
    return {k: float(np.mean(v)) for k, v in res.items()}

def eval_loo():
    accum = {k: [] for k in ["clip", "recon", "mean", "max", "meta"]}
    for held in gens:
        r = eval_seen([g for g in gens if g != held])
        for k in accum: accum[k].append(r[k])
    return {k: round(float(np.mean(v)), 4) for k, v in accum.items()}

out = {"3seen": {k: round(v, 4) for k, v in eval_seen(SEEN3).items()}, "loo": eval_loo(),
       "baseline_clip": {"3seen": 0.917, "loo": 0.961}}
print("3-seen:", out["3seen"])
print("LOO   :", out["loo"])
(_T.parent / "results_novel_v2.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_novel_v2.json")
