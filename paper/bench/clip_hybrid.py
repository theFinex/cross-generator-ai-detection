"""
CLIP hybrid cross-generator detector = discriminative probe (mean) + one-class
real-manifold floor (no-collapse), fused leak-free via train-real calibration.

Branches (all on cached frozen CLIP ViT-L/14 features):
  DISC  : logistic real-vs-fake trained on SEEN generators (Ojha-style baseline)
  OC    : Ledoit-Wolf Mahalanobis distance to the real bank (one-class)
  HYBRID: z-calibrate each on TRAIN reals, take max  (flag if EITHER says fake)

Same leave-generators-out split as the ResNet18 gap (seen = FLUX-dev/schnell + SD3).
Reports per-generator + mean-unseen + worst AUC for DISC, OC, HYBRID vs ResNet18.
Run: python bench/clip_hybrid.py
"""
import os, json, pathlib
_THIS = pathlib.Path(__file__).resolve()
CACHE = _THIS.parent / "clip_features.npz"

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)
SEEN = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]
RESNET = {"firefly": None}  # filled from results_crossgen_gap for printing
BASE_MEAN, BASE_WORST = 0.715, 0.316

d = np.load(CACHE, allow_pickle=True)
X = d["X"]; groups = np.array([str(g) for g in d["groups"]])
gens = sorted([g for g in set(groups) if g.startswith("fake__")])
unseen = [g for g in gens if g not in SEEN]

# real split: 60% bank/train, 40% test
ridx = np.where(groups == "real")[0]; rng.shuffle(ridx)
kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]

# seen-generator fakes split 60/40 (train / in-dist test)
seen_tr, seen_te = [], []
for g in SEEN:
    gi = np.where(groups == g)[0]; rng.shuffle(gi); k = int(len(gi)*0.6)
    seen_tr += list(gi[:k]); seen_te += list(gi[k:])
seen_tr = np.array(seen_tr); seen_te = np.array(seen_te)

# DISC: logistic on bank reals (0) + seen-gen train fakes (1)
Xtr = np.concatenate([X[bank_r], X[seen_tr]])
ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])
disc = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)).fit(Xtr, ytr)
def disc_score(Z): return disc.predict_proba(Z)[:, 1]

# OC: Ledoit-Wolf Mahalanobis to bank reals
lw = LedoitWolf().fit(X[bank_r]); mean = X[bank_r].mean(0); prec = lw.precision_.astype(np.float32)
def oc_score(Z):
    dd = Z - mean; return np.einsum("ij,jk,ik->i", dd, prec, dd)

# leak-free calibration on TRAIN(bank) reals
def zparams(fn):
    s = fn(X[bank_r]); return s.mean(), s.std() + 1e-8
md, sd_ = zparams(disc_score); mo, so = zparams(oc_score)
def hybrid_score(Z):
    return np.maximum((disc_score(Z)-md)/sd_, (oc_score(Z)-mo)/so)

def per_gen(scorefn, gen_list):
    out = {}
    for g in gen_list:
        gi = np.where(groups == g)[0]
        Z = np.concatenate([X[test_r], X[gi]])
        y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        out[g.replace("fake__", "")] = round(float(roc_auc_score(y, scorefn(Z))), 4)
    return out

methods = {"DISC (Ojha-style)": disc_score, "OC (one-class)": oc_score, "HYBRID": hybrid_score}
report = {"seen": SEEN, "n_unseen": len(unseen),
          "baseline_resnet18": {"mean_unseen": BASE_MEAN, "worst": BASE_WORST}, "methods": {}}
print(f"unseen generators ({len(unseen)}): {[g.replace('fake__','') for g in unseen]}\n")
for name, fn in methods.items():
    pg = per_gen(fn, unseen)
    mean = round(float(np.mean(list(pg.values()))), 4); worst = min(pg.values())
    indist = per_gen(fn, SEEN)
    report["methods"][name] = {"mean_unseen_auc": mean, "worst_auc": worst,
                               "in_distribution": indist, "per_generator": pg}
    print(f"[{name}]  mean unseen={mean:.4f}  worst={worst:.4f}")
    for g, a in sorted(pg.items(), key=lambda x: x[1])[:4]:
        print(f"     {g:22s} {a:.4f}")
print(f"\nResNet18 baseline: mean unseen={BASE_MEAN}  worst={BASE_WORST} (SD2, below chance)")
(_THIS.parent / "results_hybrid.json").write_text(json.dumps(report, indent=2))
print("saved -> bench/results_hybrid.json")
