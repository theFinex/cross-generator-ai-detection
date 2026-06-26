"""
Leave-one-generator-out (LOO) evaluation over all 14 generators + multi-seed CNN.

For each held-out generator g: train on (train reals + all OTHER generators' fakes),
test on (held-out test reals + g's fakes). Rotate over all 14 generators.
Class imbalance handled with balanced weights. One-class is generator-agnostic
(fit on train reals once). Reports per-method mean LOO AUC + 95% CI across the 14
held-out generators, and a 5-seed ResNet variance check on the 3-seen protocol.

Run: python bench/loo_eval.py [EPOCHS]   ->  bench/results_loo.json
"""
import os, sys, json, pathlib, time
_T = pathlib.Path(__file__).resolve(); sys.path.insert(0, str(_T.parent.parent / "src"))
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
CACHE = _T.parent / "clip_features.npz"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 4
CROP = 256

import numpy as np
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import torch, torch.nn as nn
from torchvision import transforms, models

rng = np.random.default_rng(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# master list aligned with CLIP cache
buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
files, group = [], []
for b in buckets:
    for f in sorted((DATA/b).glob("*.png")):
        files.append(str(f)); group.append(b)
group = np.array(group)
cache = np.load(CACHE, allow_pickle=True); Xclip = cache["X"]; cg = np.array([str(g) for g in cache["groups"]])
assert list(cg) == list(group), "cache mismatch"
gens = sorted([g for g in set(group) if g.startswith("fake__")])

# classical features
from cpu_algorithm import CPUDCDDetector
det = CPUDCDDetector()
yy, xx = np.ogrid[-128:128, -128:128]; flatR = np.clip(np.sqrt(xx**2+yy**2).astype(int), 0, 127).ravel()
print("classical features + preloading images ...", flush=True)
DCD = np.zeros((len(files), 4)); SPEC = np.zeros((len(files), 4096))
norm = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
to224 = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), norm])
IMG = torch.zeros(len(files), 3, 224, 224)
for i, p in enumerate(files):
    im = Image.open(p).convert("RGB"); IMG[i] = to224(im)
    g = np.asarray(im.convert("L").resize((CROP, CROP), Image.LANCZOS), dtype=np.float64)
    o = det.detect(g/255.0); DCD[i] = [o["psd_ratio_feature"], o["noise_signal_corr"], o["noise_uniformity"], o["mid_freq_ratio"]]
    f = np.fft.fftshift(np.fft.fft2(g-g.mean())); mag = np.log10(np.abs(f)+1e-6)
    cr = mag[96:160, 96:160]; SPEC[i] = ((cr-cr.mean())/(cr.std()+1e-8)).ravel()
    if (i+1) % 600 == 0: print(f"  {i+1}/{len(files)}", flush=True)

ridx = np.where(group == "real")[0]; rng.shuffle(ridx); kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]

def train_resnet(tr_idx, ytr, seed, epochs):
    torch.manual_seed(seed)
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); net.fc = nn.Linear(net.fc.in_features, 2); net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    w = torch.tensor([1.0, float((ytr == 0).sum())/max(1, (ytr == 1).sum())], dtype=torch.float32).to(dev)  # balance
    lf = nn.CrossEntropyLoss(weight=w)
    tr = np.array(tr_idx); yt = np.array(ytr)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(len(tr))
        for s in range(0, len(tr), 32):
            b = tr[perm[s:s+32]]; yb = torch.tensor(yt[perm[s:s+32]]).long().to(dev)
            opt.zero_grad(); out = net(IMG[b].to(dev)); loss = lf(out, yb); loss.backward(); opt.step()
    net.eval(); return net

def resnet_scores(net, idx):
    out = np.zeros(len(idx))
    with torch.no_grad():
        for s in range(0, len(idx), 128):
            b = idx[s:s+128]; out[s:s+len(b)] = torch.softmax(net(IMG[b].to(dev)), 1)[:, 1].cpu().numpy()
    return out

# one-class (generator-agnostic, fit once)
lw = LedoitWolf().fit(Xclip[bank_r]); cmean = Xclip[bank_r].mean(0); prec = lw.precision_.astype(np.float32)
def oc(idx): d = Xclip[idx]-cmean; return np.einsum("ij,jk,ik->i", d, prec, d)

print("LOO over 14 generators ...", flush=True)
per = {m: {} for m in ["DCD-4 physics", "2-D spectrum", "ResNet18", "Frozen-CLIP probe", "One-class CLIP"]}
for gi_name in gens:
    g = gi_name
    other = [x for x in gens if x != g]
    tr_fake = np.concatenate([np.where(group == o)[0] for o in other])
    tr_idx = np.concatenate([bank_r, tr_fake]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(tr_fake))])
    g_idx = np.where(group == g)[0]
    te_idx = np.concatenate([test_r, g_idx]); yte = np.concatenate([np.zeros(len(test_r)), np.ones(len(g_idx))])
    gn = g.replace("fake__", "")
    # cheap methods (balanced)
    for name, X in [("DCD-4 physics", DCD), ("2-D spectrum", SPEC), ("Frozen-CLIP probe", Xclip)]:
        if name == "2-D spectrum":
            clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.07, max_depth=4, random_state=0,
                                                 class_weight="balanced").fit(X[tr_idx], ytr)
        else:
            clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(X[tr_idx], ytr)
        per[name][gn] = round(float(roc_auc_score(yte, clf.predict_proba(X[te_idx])[:, 1])), 4)
    per["One-class CLIP"][gn] = round(float(roc_auc_score(yte, oc(te_idx))), 4)
    net = train_resnet(tr_idx, ytr.astype(int), seed=42, epochs=EPOCHS)
    per["ResNet18"][gn] = round(float(roc_auc_score(yte, resnet_scores(net, te_idx))), 4)
    print(f"  held-out {gn:22s} CLIP={per['Frozen-CLIP probe'][gn]:.3f} ResNet={per['ResNet18'][gn]:.3f} OC={per['One-class CLIP'][gn]:.3f}", flush=True)

def summ(d):
    v = np.array(list(d.values()))
    boot = [np.mean(rng.choice(v, len(v), replace=True)) for _ in range(2000)]
    return {"mean": round(float(v.mean()), 4), "ci": [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)],
            "worst": round(float(v.min()), 4), "per_generator": d}

out = {"protocol": "leave-one-generator-out over 14 generators; balanced class weights; CI bootstrap over 14 held-out AUCs",
       "methods": {m: summ(per[m]) for m in per}}
for m in per: print(f"[{m}] LOO mean={out['methods'][m]['mean']} CI{out['methods'][m]['ci']} worst={out['methods'][m]['worst']}", flush=True)

# ---- multi-seed ResNet on the 3-seen protocol ----
print("\nmulti-seed ResNet (3-seen protocol) ...", flush=True)
SEEN = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]
unseen = [g for g in gens if g not in SEEN]
seen_tr = np.concatenate([np.where(group == s)[0][:int(200*0.6)] for s in SEEN])
tr_idx = np.concatenate([bank_r, seen_tr]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])
seed_means = []
for seed in [0, 1, 2, 3, 4]:
    net = train_resnet(tr_idx, ytr.astype(int), seed=seed, epochs=EPOCHS)
    aucs = []
    for g in unseen:
        gi = np.where(group == g)[0]; te = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        aucs.append(roc_auc_score(y, resnet_scores(net, te)))
    seed_means.append(float(np.mean(aucs)))
    print(f"  seed {seed}: mean unseen = {seed_means[-1]:.4f}", flush=True)
out["resnet_multiseed_3seen"] = {"seed_means": [round(x, 4) for x in seed_means],
                                 "mean": round(float(np.mean(seed_means)), 4), "std": round(float(np.std(seed_means)), 4)}
print(f"ResNet 3-seen multi-seed: {out['resnet_multiseed_3seen']['mean']} +/- {out['resnet_multiseed_3seen']['std']}", flush=True)
(_T.parent / "results_loo.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_loo.json")
