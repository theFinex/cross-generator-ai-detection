"""
Rigorous test of 5-crop pooling vs single-crop CLIP: per-generator AUC, bootstrap
95% CIs, and a PAIRED bootstrap CI on the improvement (pool - center) to check it
is real, not noise. Both 3-seen and LOO protocols.
Run: python bench/multiview_ci.py -> bench/results_multiview_ci.json
"""
import json, pathlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

_T = pathlib.Path(__file__).resolve()
d = np.load(_T.parent / "multiview_features.npz", allow_pickle=True)
CENTER = d["center"].astype(np.float64); POOL = d["pool"].astype(np.float64)
group = np.array([str(g) for g in d["groups"]])
gens = sorted([g for g in set(group) if g.startswith("fake__")])
SEEN3 = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]
rng = np.random.default_rng(0)

def probe(X, seen):
    r2 = np.random.default_rng(42); ridx = np.where(group == "real")[0]; r2.shuffle(ridx)
    kb = int(len(ridx)*0.6); bank, test_r = ridx[:kb], ridx[kb:]
    si = []
    for g in seen:
        gi = np.where(group == g)[0]; r2.shuffle(gi); si += list(gi[:int(len(gi)*0.6)])
    si = np.array(si); tr = np.concatenate([bank, si]); y = np.concatenate([np.zeros(len(bank)), np.ones(len(si))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X[tr], y)
    return clf.predict_proba(X)[:, 1], test_r

def per_gen_scores(X, seen):
    cp, test_r = probe(X, seen)
    unseen = [g for g in gens if g not in seen]
    out = {}
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); yy = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        out[g] = (cp[te], yy)
    return out

def analyze(seen_list_fn, tag):
    # collect per-gen (score_center, score_pool, y) aligned
    if tag == "3seen":
        sc = per_gen_scores(CENTER, SEEN3); sp = per_gen_scores(POOL, SEEN3)
        gen_keys = list(sc.keys())
        data = {g: (sc[g][0], sp[g][0], sc[g][1]) for g in gen_keys}
    else:  # LOO: each gen held out
        data = {}
        for held in gens:
            seen = [g for g in gens if g != held]
            c = per_gen_scores(CENTER, seen)[held]; p = per_gen_scores(POOL, seen)[held]
            data[held] = (c[0], p[0], c[1])
    gen_keys = list(data.keys())
    center_auc = {g: roc_auc_score(data[g][2], data[g][0]) for g in gen_keys}
    pool_auc = {g: roc_auc_score(data[g][2], data[g][1]) for g in gen_keys}
    # paired bootstrap over images within each gen, averaged across gens
    cm, pm, diff = [], [], []
    for _ in range(2000):
        cs, ps = [], []
        for g in gen_keys:
            sc_, sp_, y = data[g]; idx = rng.integers(0, len(y), len(y))
            if len(set(y[idx])) < 2: continue
            cs.append(roc_auc_score(y[idx], sc_[idx])); ps.append(roc_auc_score(y[idx], sp_[idx]))
        cm.append(np.mean(cs)); pm.append(np.mean(ps)); diff.append(np.mean(ps) - np.mean(cs))
    def ci(a): return [round(float(np.percentile(a, 2.5)), 4), round(float(np.percentile(a, 97.5)), 4)]
    return {"center_mean": round(float(np.mean(list(center_auc.values()))), 4), "center_ci": ci(cm),
            "pool_mean": round(float(np.mean(list(pool_auc.values()))), 4), "pool_ci": ci(pm),
            "improvement_mean": round(float(np.mean(diff)), 4), "improvement_ci": ci(diff),
            "significant": bool(np.percentile(diff, 2.5) > 0),
            "per_gen": {g.replace("fake__", ""): {"center": round(center_auc[g], 3), "pool": round(pool_auc[g], 3)} for g in gen_keys}}

res = {"3seen": analyze(None, "3seen"), "loo": analyze(None, "loo")}
for tag in ["3seen", "loo"]:
    r = res[tag]
    print(f"[{tag}] center={r['center_mean']} {r['center_ci']} | pool={r['pool_mean']} {r['pool_ci']} | "
          f"improvement={r['improvement_mean']} {r['improvement_ci']} significant={r['significant']}")
(_T.parent / "results_multiview_ci.json").write_text(json.dumps(res, indent=2))
print("saved -> bench/results_multiview_ci.json")
