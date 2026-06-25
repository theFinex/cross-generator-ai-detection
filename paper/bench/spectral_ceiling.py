"""
Cheap 'achievable ceiling' detector for real-vs-AI images, grounded in the
spectral-fingerprint literature (Durall et al. 2020; Frank et al. 2020).

Feature = azimuthally-averaged log power spectrum (radial profile) of the FFT.
GAN/diffusion up-sampling leaves a detectable high-frequency signature here.
Classifier = logistic + histogram gradient boosting, honest 5-fold CV AUC (sklearn).

Run: python bench/spectral_ceiling.py
Writes bench/results_spectral.json
"""
import sys, os, json, pathlib, time
_THIS = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "jamiewithofs_deepfake_and_real_images"
CROP = 256
NB = 128   # radial bins

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_predict, StratifiedKFold

# precompute radial bin index for CROP x CROP
cy = cx = CROP // 2
yy, xx = np.ogrid[-cy:CROP-cy, -cx:CROP-cx]
R = np.sqrt(xx**2 + yy**2).astype(int)
R = np.clip(R, 0, NB - 1)
flatR = R.ravel()
counts = np.bincount(flatR, minlength=NB)


def load_gray_crop(path, size=CROP):
    img = Image.open(path).convert("L")
    w, h = img.size
    if min(w, h) < size:
        s = size/min(w, h); img = img.resize((int(round(w*s)), int(round(h*s))), Image.LANCZOS); w, h = img.size
    l, t = (w-size)//2, (h-size)//2
    return np.asarray(img.crop((l, t, l+size, t+size)), dtype=np.float64)


def azimuthal_logpsd(img):
    f = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    psd2 = (np.abs(f)**2).ravel()
    radial = np.bincount(flatR, weights=psd2, minlength=NB) / np.maximum(counts, 1)
    prof = np.log10(radial + 1e-8)
    # normalize: subtract DC-ish offset so it's about spectral SHAPE not energy
    prof = prof - prof[1]
    return prof


def main():
    X, y = [], []
    t0 = time.perf_counter()
    for cls, lab in [("real", 1), ("fake", 0)]:
        files = sorted((DATA/cls).glob("*.png"))
        for i, f in enumerate(files):
            try:
                X.append(azimuthal_logpsd(load_gray_crop(f))); y.append(lab)
            except Exception:
                continue
            if (i+1) % 400 == 0: print(f"  {cls}: {i+1}/{len(files)}", flush=True)
    X = np.array(X); y = np.array(y, dtype=np.int32)
    print(f"X={X.shape}  {time.perf_counter()-t0:.1f}s feature extraction", flush=True)
    np.savez(_THIS.parent / "spectral_features.npz", X=X, y=y)

    res = {"n": int(len(y)), "n_bins": NB, "feature": "azimuthal log-PSD"}
    # logistic
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
    oof = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    res["logistic_cv_auc"] = round(float(roc_auc_score(y, oof)), 4)
    # gradient boosting
    gb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=4, random_state=42)
    oofg = cross_val_predict(gb, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    res["hgb_cv_auc"] = round(float(roc_auc_score(y, oofg)), 4)

    # accuracy at 0.5 for the better model
    best = oofg if res["hgb_cv_auc"] >= res["logistic_cv_auc"] else oof
    res["best_model"] = "HGB" if res["hgb_cv_auc"] >= res["logistic_cv_auc"] else "logistic"
    res["best_cv_auc"] = max(res["hgb_cv_auc"], res["logistic_cv_auc"])
    res["accuracy_at_0.5"] = round(float(((best >= 0.5).astype(int) == y).mean()), 4)

    (_THIS.parent / "results_spectral.json").write_text(json.dumps(res, indent=2))
    print("\n" + "="*55)
    print("SPECTRAL-FINGERPRINT CEILING (real 256px faces, n=%d)" % len(y))
    print("="*55)
    print(f"  logistic 5-fold CV AUC = {res['logistic_cv_auc']:.4f}")
    print(f"  HGB      5-fold CV AUC = {res['hgb_cv_auc']:.4f}")
    print(f"  best = {res['best_model']}  AUC={res['best_cv_auc']:.4f}  acc@0.5={res['accuracy_at_0.5']:.3f}")
    print("  (vs training-free CPU DCD hand-crafted 0.569 / learned-fusion 0.641)")
    print("saved -> bench/results_spectral.json")


if __name__ == "__main__":
    main()
