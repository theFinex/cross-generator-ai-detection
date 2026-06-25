"""
Honest 'proper combination' ceiling for the training-free CPU DCD features.

Computes the 4 component features on every real/fake image, then reports:
  - each single-feature AUC (directional)
  - 5-fold cross-validated logistic-regression AUC (learned fusion, no overfit)
Also saves per-image features to bench/features_real.npz for later redesign.

Run: python bench/run_real_combo.py
"""
import sys, os, json, pathlib, time
_THIS = pathlib.Path(__file__).resolve()
_PAPER = _THIS.parent.parent
sys.path.insert(0, str(_PAPER / "src"))

import numpy as np
from PIL import Image
from cpu_algorithm import CPUDCDDetector
from utils import compute_auc

DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "jamiewithofs_deepfake_and_real_images"
CROP = 256
FEATS = ["psd_ratio_feature", "noise_signal_corr", "noise_uniformity", "mid_freq_ratio"]


def load_gray_crop(path, size=CROP):
    img = Image.open(path).convert("L")
    w, h = img.size
    if min(w, h) < size:
        s = size / min(w, h); img = img.resize((int(round(w*s)), int(round(h*s))), Image.LANCZOS); w, h = img.size
    l, t = (w - size)//2, (h - size)//2
    return np.asarray(img.crop((l, t, l+size, t+size)), dtype=np.float64) / 255.0


def main():
    det = CPUDCDDetector()
    X, y = [], []
    for cls, lab in [("real", 1), ("fake", 0)]:
        files = sorted((DATA/cls).glob("*.png"))
        for i, f in enumerate(files):
            try:
                out = det.detect(load_gray_crop(f))
            except Exception:
                continue
            X.append([out[k] for k in FEATS]); y.append(lab)
            if (i+1) % 250 == 0: print(f"  {cls}: {i+1}/{len(files)}", flush=True)
    X = np.array(X); y = np.array(y, dtype=np.int32)
    np.savez(_THIS.parent / "features_real.npz", X=X, y=y, feat_names=np.array(FEATS))
    print(f"\nX={X.shape}  real={int(y.sum())} fake={int((y==0).sum())}")

    # single-feature directional AUCs
    print("\nSingle-feature directional AUC:")
    for j, k in enumerate(FEATS):
        a = compute_auc(X[:, j], y)
        print(f"  {k:20s} {max(a,1-a):.4f}  (raw {a:.4f}, higher in {'real' if a>=.5 else 'fake'})")

    # 5-fold stratified CV logistic regression (learned fusion)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        from sklearn.model_selection import StratifiedKFold
    except Exception as e:
        print("sklearn missing:", e); return

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(y))
    coefs = []
    for tr, te in skf.split(X, y):
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(max_iter=1000).fit(sc.transform(X[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
        coefs.append(clf.coef_[0])
    cv_auc = compute_auc(oof, y)
    mean_coef = np.mean(coefs, axis=0)
    print(f"\n5-fold CV logistic-fusion AUC = {cv_auc:.4f}")
    print("  learned weights:", {k: round(float(c), 3) for k, c in zip(FEATS, mean_coef)})

    res = {"n": int(len(y)), "cv_logistic_auc": round(float(cv_auc), 4),
           "single_feature_directional_auc": {k: round(float(max(compute_auc(X[:, j], y), 1-compute_auc(X[:, j], y))), 4) for j, k in enumerate(FEATS)},
           "learned_weights": {k: round(float(c), 4) for k, c in zip(FEATS, mean_coef)}}
    (_THIS.parent / "results_real_combo.json").write_text(json.dumps(res, indent=2))
    print("\nsaved -> bench/results_real_combo.json")


if __name__ == "__main__":
    main()
