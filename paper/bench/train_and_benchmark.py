"""
Real-data benchmark for the DCD study (academic protocol).

All methods TRAIN on the official train split and are evaluated on the official
TEST split (no leakage). Methods:
  1. DCD-4 features        (classical) -> logistic
  2. Radial log-PSD        (Durall/Frank 2020) -> logistic
  3. 2D reduced spectrum   -> hist gradient boosting
  4. ResNet18 fine-tuned   (deep baseline)

Reports test AUC / accuracy / F1 for each. Writes bench/results_benchmark.json.
Run: python bench/train_and_benchmark.py [EPOCHS]
"""
import sys, os, json, pathlib, time
_THIS = pathlib.Path(__file__).resolve()
_PAPER = _THIS.parent.parent
sys.path.insert(0, str(_PAPER / "src"))
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 6

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from cpu_algorithm import CPUDCDDetector

ROOT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "jamiewithofs_deepfake_and_real_images"
CROP = 256
det = CPUDCDDetector()

# radial bins
cy = cx = CROP // 2
yy, xx = np.ogrid[-cy:CROP-cy, -cx:CROP-cx]
R = np.clip(np.sqrt(xx**2 + yy**2).astype(int), 0, 127)
flatR = R.ravel(); rcounts = np.bincount(flatR, minlength=128)


def gray_crop(path):
    im = Image.open(path).convert("L"); w, h = im.size
    if min(w, h) < CROP:
        s = CROP/min(w, h); im = im.resize((int(round(w*s)), int(round(h*s))), Image.LANCZOS); w, h = im.size
    l, t = (w-CROP)//2, (h-CROP)//2
    return np.asarray(im.crop((l, t, l+CROP, t+CROP)), dtype=np.float64)


def feats(img):
    out = det.detect(img / 255.0)
    dcd4 = [out["psd_ratio_feature"], out["noise_signal_corr"], out["noise_uniformity"], out["mid_freq_ratio"]]
    f = np.fft.fftshift(np.fft.fft2(img - img.mean()))
    psd2 = (np.abs(f)**2)
    radial = np.bincount(flatR, weights=psd2.ravel(), minlength=128) / np.maximum(rcounts, 1)
    rad = np.log10(radial + 1e-8); rad = rad - rad[1]
    mag = np.log10(np.abs(f) + 1e-6); c = CROP//2; h = 32
    crop = mag[c-h:c+h, c-h:c+h]; crop = (crop - crop.mean())/(crop.std()+1e-8)
    return np.array(dcd4), rad, crop.ravel()


def load_split(split):
    Xd, Xr, X2, y, paths = [], [], [], [], []
    for cls, lab in [("real", 1), ("fake", 0)]:
        for p in sorted((ROOT/split/cls).glob("*.png")):
            try:
                d, r, t = feats(gray_crop(p))
            except Exception:
                continue
            Xd.append(d); Xr.append(r); X2.append(t); y.append(lab); paths.append(str(p))
    return (np.array(Xd), np.array(Xr), np.array(X2), np.array(y), paths)


def metrics(y, score, name):
    auc = roc_auc_score(y, score)
    pred = (score >= 0.5).astype(int)
    return {"method": name, "auc": round(float(auc), 4),
            "accuracy": round(float(accuracy_score(y, pred)), 4),
            "f1": round(float(f1_score(y, pred)), 4)}


def main():
    print("Extracting classical features (train) ...", flush=True)
    Xd_tr, Xr_tr, X2_tr, y_tr, _ = load_split("train")
    print(f"  train: {len(y_tr)}", flush=True)
    print("Extracting classical features (test) ...", flush=True)
    Xd_te, Xr_te, X2_te, y_te, _ = load_split("test")
    print(f"  test: {len(y_te)}", flush=True)

    results = []
    # 1. DCD-4 logistic
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xd_tr, y_tr)
    results.append(metrics(y_te, m.predict_proba(Xd_te)[:, 1], "DCD-4 features (logistic)"))
    # 2. radial spectrum logistic
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xr_tr, y_tr)
    results.append(metrics(y_te, m.predict_proba(Xr_te)[:, 1], "Radial log-PSD (logistic)"))
    # 3. 2D spectrum HGB
    m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_depth=4, random_state=42).fit(X2_tr, y_tr)
    results.append(metrics(y_te, m.predict_proba(X2_te)[:, 1], "2D reduced spectrum (HGB)"))

    # 4. ResNet18 fine-tune
    try:
        cnn = train_cnn()
        results.append(cnn)
    except Exception as e:
        import traceback; traceback.print_exc()
        results.append({"method": "ResNet18", "error": str(e)[:120]})

    out = {"dataset": "JamieWithofs/Deepfake-and-real-images",
           "protocol": "train on official train split, eval on official test split",
           "n_train": int(len(y_tr)), "n_test": int(len(y_te)),
           "results": results}
    (_THIS.parent / "results_benchmark.json").write_text(json.dumps(out, indent=2))
    print("\n" + "="*60)
    for r in results:
        if "auc" in r:
            print(f"  {r['method']:32s} AUC={r['auc']:.4f}  acc={r['accuracy']:.3f}  F1={r['f1']:.3f}")
        else:
            print(f"  {r['method']:32s} ERROR {r.get('error')}")
    print("saved -> bench/results_benchmark.json")


def train_cnn():
    import torch, torch.nn as nn
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms, models
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n[CNN] device={dev}, fine-tuning ResNet18 for {EPOCHS} epochs ...", flush=True)
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
    tf_te = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])
    ds_tr = datasets.ImageFolder(str(ROOT/"train"), transform=tf_tr)
    ds_te = datasets.ImageFolder(str(ROOT/"test"), transform=tf_te)
    # ImageFolder classes sorted: ['fake','real'] -> real index = 1
    real_idx = ds_tr.class_to_idx["real"]
    dl_tr = DataLoader(ds_tr, batch_size=32, shuffle=True, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=64, shuffle=False, num_workers=0)
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    lossf = nn.CrossEntropyLoss()
    for ep in range(EPOCHS):
        net.train(); t0 = time.perf_counter(); tot = 0.0
        for x, yb in dl_tr:
            x, yb = x.to(dev), yb.to(dev)
            opt.zero_grad(); out = net(x); loss = lossf(out, yb); loss.backward(); opt.step()
            tot += loss.item()*len(x)
        print(f"  epoch {ep+1}/{EPOCHS} loss={tot/len(ds_tr):.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)
    net.eval()
    scores, ys = [], []
    with torch.no_grad():
        for x, yb in dl_te:
            p = torch.softmax(net(x.to(dev)), dim=1)[:, real_idx].cpu().numpy()
            scores.append(p); ys.append(yb.numpy())
    scores = np.concatenate(scores); ys = np.concatenate(ys)
    y_real = (ys == real_idx).astype(int)
    torch.save(net.state_dict(), _THIS.parent / "resnet18_dcd.pt")
    return metrics(y_real, scores, "ResNet18 fine-tuned (deep)")


if __name__ == "__main__":
    main()
