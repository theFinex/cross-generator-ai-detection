"""
Complete the cross-generator table: DCD physics features + 2D spectrum on the
SAME synthbuster leave-generators-out protocol (train on FLUX-dev/schnell/SD3).
Reports in-distribution + mean-unseen + worst AUC for each, to sit alongside
ResNet18 / CLIP-probe / one-class in the paper's main table.

Run: python bench/crossgen_baselines.py   ->  bench/results_crossgen_baselines.json
"""
import os, sys, json, pathlib
_THIS = pathlib.Path(__file__).resolve()
sys.path.insert(0, str(_THIS.parent.parent / "src"))
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
CROP = 256

import numpy as np
from PIL import Image
from cpu_algorithm import CPUDCDDetector
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

rng = np.random.default_rng(42)
det = CPUDCDDetector()
SEEN = ["FLUX.1-dev", "FLUX.1-schnell", "SD3-medium"]

cy = cx = CROP // 2
yy, xx = np.ogrid[-cy:CROP-cy, -cx:CROP-cx]
R = np.clip(np.sqrt(xx**2+yy**2).astype(int), 0, 127); flatR = R.ravel()

def gray(path):
    im = Image.open(path).convert("L"); w, h = im.size
    s = min(w, h); l, t = (w-s)//2, (h-s)//2
    return np.asarray(im.crop((l, t, l+s, t+s)).resize((CROP, CROP), Image.LANCZOS), dtype=np.float64)

def feats(path):
    g = gray(path)
    out = det.detect(g/255.0)
    dcd4 = [out["psd_ratio_feature"], out["noise_signal_corr"], out["noise_uniformity"], out["mid_freq_ratio"]]
    f = np.fft.fftshift(np.fft.fft2(g-g.mean()))
    mag = np.log10(np.abs(f)+1e-6); c = CROP//2; h = 32
    cr = mag[c-h:c+h, c-h:c+h]; cr = (cr-cr.mean())/(cr.std()+1e-8)
    return np.array(dcd4), cr.ravel()

# collect features per bucket
buckets = ["real"] + [f"fake__{g.name.replace('fake__','')}" for g in DATA.glob("fake__*")]
DCD, SPEC, GROUP = [], [], []
for b in sorted(set(buckets)):
    for p in sorted((DATA/b).glob("*.png")):
        try:
            d, s = feats(p)
        except Exception:
            continue
        DCD.append(d); SPEC.append(s); GROUP.append(b)
DCD = np.array(DCD); SPEC = np.array(SPEC); GROUP = np.array(GROUP)
print("features:", DCD.shape, SPEC.shape, flush=True)

ridx = np.where(GROUP == "real")[0]; rng.shuffle(ridx); kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]
seen_tr, seen_te = [], []
for g in SEEN:
    gi = np.where(GROUP == f"fake__{g}")[0]; rng.shuffle(gi); k = int(len(gi)*0.6)
    seen_tr += list(gi[:k]); seen_te += list(gi[k:])
seen_tr, seen_te = np.array(seen_tr), np.array(seen_te)
gens = sorted([g for g in set(GROUP) if g.startswith("fake__")])
unseen = [g for g in gens if g.replace("fake__", "") not in SEEN]

def run(F, clf_factory, name):
    Xtr = np.concatenate([F[bank_r], F[seen_tr]]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])
    clf = clf_factory().fit(Xtr, ytr)
    def per(gen_list):
        o = {}
        for g in gen_list:
            gi = np.where(GROUP == g)[0]
            Z = np.concatenate([F[test_r], F[gi]]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
            o[g.replace("fake__", "")] = round(float(roc_auc_score(y, clf.predict_proba(Z)[:, 1])), 4)
        return o
    pg = per(unseen); ind = per([f"fake__{g}" for g in SEEN])
    mean = round(float(np.mean(list(pg.values()))), 4); worst = min(pg.values())
    print(f"[{name}] in-dist={round(np.mean(list(ind.values())),4)}  mean unseen={mean}  worst={worst}", flush=True)
    return {"in_distribution_mean": round(float(np.mean(list(ind.values()))), 4),
            "mean_unseen_auc": mean, "worst_auc": worst, "per_generator": pg}

res = {
    "DCD-4 physics (logistic)": run(DCD, lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)), "DCD-4"),
    "2D spectrum (HGB)": run(SPEC, lambda: HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_depth=4, random_state=42), "2D-spec"),
}
(_THIS.parent / "results_crossgen_baselines.json").write_text(json.dumps(res, indent=2))
print("saved -> bench/results_crossgen_baselines.json")
