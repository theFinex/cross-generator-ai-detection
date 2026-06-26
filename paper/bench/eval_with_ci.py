"""
Unified cross-generator evaluation with bootstrap 95% CIs.

ALL five detectors on ONE shared fixed split (seed 42), per-image scores, then
1000-sample bootstrap CIs for per-generator AUC and mean-unseen AUC.

Split: reals 60% bank/train / 40% test; seen generators (FLUX-dev/schnell, SD3)
60% train / 40% in-dist test; the other 10 generators are unseen (held out).

Run: python bench/eval_with_ci.py [EPOCHS]   ->  bench/results_ci.json
"""
import os, sys, json, pathlib, time
_T = pathlib.Path(__file__).resolve(); sys.path.insert(0, str(_T.parent.parent / "src"))
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
CACHE = _T.parent / "clip_features.npz"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
CROP = 256
SEEN = ["fake__FLUX.1-dev", "fake__FLUX.1-schnell", "fake__SD3-medium"]

import numpy as np
from PIL import Image
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

rng = np.random.default_rng(42)
torch.manual_seed(42)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- master file list aligned with the CLIP cache order ----
buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
files, group = [], []
for b in buckets:
    for f in sorted((DATA/b).glob("*.png")):
        files.append(f); group.append(b)
group = np.array(group); files = np.array([str(x) for x in files])

cache = np.load(CACHE, allow_pickle=True)
Xclip = cache["X"]; cg = np.array([str(g) for g in cache["groups"]])
assert len(Xclip) == len(files) and list(cg) == list(group), "cache/order mismatch"

# ---- shared split ----
ridx = np.where(group == "real")[0]; rng.shuffle(ridx); kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]
seen_tr, seen_te = [], []
for g in SEEN:
    gi = np.where(group == g)[0]; rng.shuffle(gi); k = int(len(gi)*0.6)
    seen_tr += list(gi[:k]); seen_te += list(gi[k:])
seen_tr = np.array(seen_tr); seen_te = np.array(seen_te)
gens = sorted([g for g in set(group) if g.startswith("fake__")])
unseen = [g for g in gens if g not in SEEN]
train_idx = np.concatenate([bank_r, seen_tr])
ytrain = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])

# ---- classical features (DCD-4, 2D spectrum) ----
from cpu_algorithm import CPUDCDDetector
det = CPUDCDDetector()
cyy = CROP//2; yy, xx = np.ogrid[-cyy:CROP-cyy, -cyy:CROP-cyy]
flatR = np.clip(np.sqrt(xx**2+yy**2).astype(int), 0, 127).ravel()
def feats(path):
    im = Image.open(path).convert("L"); w, h = im.size; s = min(w, h); l, t = (w-s)//2, (h-s)//2
    g = np.asarray(im.crop((l, t, l+s, t+s)).resize((CROP, CROP), Image.LANCZOS), dtype=np.float64)
    o = det.detect(g/255.0); dcd4 = [o["psd_ratio_feature"], o["noise_signal_corr"], o["noise_uniformity"], o["mid_freq_ratio"]]
    f = np.fft.fftshift(np.fft.fft2(g-g.mean())); mag = np.log10(np.abs(f)+1e-6); c = CROP//2
    cr = mag[c-32:c+32, c-32:c+32]; cr = (cr-cr.mean())/(cr.std()+1e-8)
    return dcd4, cr.ravel()
print("extracting classical features ...", flush=True)
DCD = np.zeros((len(files), 4)); SPEC = np.zeros((len(files), 64*64))
for i, p in enumerate(files):
    DCD[i], SPEC[i] = feats(p)
    if (i+1) % 600 == 0: print(f"  {i+1}/{len(files)}", flush=True)

# ---- ResNet18 scores (train fresh on shared split) ----
class DS(Dataset):
    def __init__(self, idx, y, tf): self.idx, self.y, self.tf = idx, y, tf
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return self.tf(Image.open(files[self.idx[i]]).convert("RGB")), float(self.y[i] if self.y is not None else 0)
norm = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
tf_tr = transforms.Compose([transforms.Resize((224,224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
tf_te = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), norm])
print(f"training ResNet18 ({EPOCHS} ep) ...", flush=True)
net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); net.fc = nn.Linear(net.fc.in_features, 2); net = net.to(dev)
opt = torch.optim.Adam(net.parameters(), lr=1e-4); lf = nn.CrossEntropyLoss()
dl = DataLoader(DS(train_idx, ytrain.astype(int), tf_tr), batch_size=32, shuffle=True)
for ep in range(EPOCHS):
    net.train()
    for x, y in dl:
        x = x.to(dev); y = y.long().to(dev); opt.zero_grad(); loss = lf(net(x), y); loss.backward(); opt.step()
    print(f"  epoch {ep+1}", flush=True)
net.eval()
resnet_score = np.zeros(len(files))
with torch.no_grad():
    dl2 = DataLoader(DS(np.arange(len(files)), None, tf_te), batch_size=64, shuffle=False)
    pos = 0
    for x, _ in dl2:
        p = torch.softmax(net(x.to(dev)), 1)[:, 1].cpu().numpy(); resnet_score[pos:pos+len(p)] = p; pos += len(p)

# ---- score functions over an index set ----
dcd_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(DCD[train_idx], ytrain)
spec_clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_depth=4, random_state=42).fit(SPEC[train_idx], ytrain)
clip_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xclip[train_idx], ytrain)
lw = LedoitWolf().fit(Xclip[bank_r]); cmean = Xclip[bank_r].mean(0); prec = lw.precision_.astype(np.float32)
def oc(idx):
    d = Xclip[idx]-cmean; return np.einsum("ij,jk,ik->i", d, prec, d)
SCORES = {
    "DCD-4 physics": lambda idx: dcd_clf.predict_proba(DCD[idx])[:, 1],
    "2-D spectrum": lambda idx: spec_clf.predict_proba(SPEC[idx])[:, 1],
    "ResNet18": lambda idx: resnet_score[idx],
    "Frozen-CLIP probe": lambda idx: clip_clf.predict_proba(Xclip[idx])[:, 1],
    "One-class CLIP": lambda idx: oc(idx),
}

def auc_ci(scores, y, n=1000):
    a = roc_auc_score(y, scores); idx = np.arange(len(y)); boot = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        if len(set(y[s].tolist())) < 2: continue
        boot.append(roc_auc_score(y[s], scores[s]))
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round(float(a), 4), [round(float(lo), 4), round(float(hi), 4)]

out = {"protocol": "shared split seed42; bank reals=%d test reals=%d; seen=%s; bootstrap n=1000; in-dist and unseen both per-generator-averaged" % (len(bank_r), len(test_r), SEEN),
       "methods": {}}
for name, fn in SCORES.items():
    per = {}
    # in-distribution: per-seen-generator AUC averaged (consistent with unseen)
    if name == "One-class CLIP":
        ind_auc = None
    else:
        ind_aucs = []
        for g in SEEN:
            gte = [i for i in seen_te if group[i] == g]
            idx = np.concatenate([test_r, gte]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gte))])
            ind_aucs.append(roc_auc_score(y, fn(idx)))
        ind_auc = round(float(np.mean(ind_aucs)), 4)
    means = []
    for g in unseen:
        gi = np.where(group == g)[0]; idx = np.concatenate([test_r, gi]); y = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        per[g.replace("fake__", "")] = auc_ci(fn(idx), y)
        means.append(per[g.replace("fake__", "")][0])
    # mean-unseen CI: resample test reals + each gen's fakes per iteration
    boot_means = []
    for _ in range(1000):
        tr_s = rng.choice(test_r, len(test_r), replace=True)
        gms = []
        for g in unseen:
            gi = np.where(group == g)[0]; gi_s = rng.choice(gi, len(gi), replace=True)
            idx = np.concatenate([tr_s, gi_s]); y = np.concatenate([np.zeros(len(tr_s)), np.ones(len(gi_s))])
            gms.append(roc_auc_score(y, fn(idx)))
        boot_means.append(np.mean(gms))
    mlo, mhi = np.percentile(boot_means, [2.5, 97.5])
    out["methods"][name] = {"in_distribution": ind_auc,
                            "mean_unseen": round(float(np.mean(means)), 4),
                            "mean_unseen_ci": [round(float(mlo), 4), round(float(mhi), 4)],
                            "worst": round(float(min(p[0] for p in per.values())), 4),
                            "per_generator": per}
    m = out["methods"][name]
    print(f"[{name}] in={m['in_distribution']} mean_unseen={m['mean_unseen']} CI{m['mean_unseen_ci']} worst={m['worst']}", flush=True)

(_T.parent / "results_ci.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_ci.json")
