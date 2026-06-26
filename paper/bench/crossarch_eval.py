"""
Cross-ARCHITECTURE test: detectors trained on DIFFUSION generators, tested on a
GAN generator (ProGAN). Isolates the architecture shift by holding the real side
fixed (synthbuster RAISE test reals) and swapping only the fake source.

Trains on diffusion 3-seen protocol (FLUX-dev/schnell + SD3); evaluates each
detector on (synthbuster test reals + ProGAN fakes). Reports AUC + 95% bootstrap CI,
next to the same detectors' mean diffusion-unseen AUC.

Run: python bench/crossarch_eval.py [EPOCHS]  ->  bench/results_crossarch.json
"""
import os, sys, json, pathlib, time
_T = pathlib.Path(__file__).resolve(); sys.path.insert(0, str(_T.parent.parent / "src"))
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
GAN = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "gan_test" / "fake__progan"
CACHE = _T.parent / "clip_features.npz"; GCACHE = _T.parent / "clip_progan.npz"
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
from torchvision import transforms, models
from cpu_algorithm import CPUDCDDetector

rng = np.random.default_rng(42); dev = "cuda" if torch.cuda.is_available() else "cpu"
det = CPUDCDDetector()
yy, xx = np.ogrid[-128:128, -128:128]; flatR = np.clip(np.sqrt(xx**2+yy**2).astype(int), 0, 127).ravel()
norm = transforms.Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])
to224 = transforms.Compose([transforms.Resize((224,224)), transforms.ToTensor(), norm])

def feats_and_img(path):
    im = Image.open(path).convert("RGB"); t = to224(im)
    g = np.asarray(im.convert("L").resize((CROP, CROP), Image.LANCZOS), dtype=np.float64)
    o = det.detect(g/255.0); dcd = [o["psd_ratio_feature"], o["noise_signal_corr"], o["noise_uniformity"], o["mid_freq_ratio"]]
    f = np.fft.fftshift(np.fft.fft2(g-g.mean())); mag = np.log10(np.abs(f)+1e-6); cr = mag[96:160, 96:160]
    return np.array(dcd), ((cr-cr.mean())/(cr.std()+1e-8)).ravel(), t

# synthbuster master aligned to CLIP cache
buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
files, group = [], []
for b in buckets:
    for f in sorted((DATA/b).glob("*.png")): files.append(str(f)); group.append(b)
group = np.array(group)
cache = np.load(CACHE, allow_pickle=True); Xclip = cache["X"]; assert list(np.array([str(g) for g in cache["groups"]])) == list(group)
print("synthbuster features (classical + img) ...", flush=True)
DCD = np.zeros((len(files), 4)); SPEC = np.zeros((len(files), 4096)); IMG = torch.zeros(len(files), 3, 224, 224)
for i, p in enumerate(files):
    DCD[i], SPEC[i], IMG[i] = feats_and_img(p)
    if (i+1) % 800 == 0: print(f"  {i+1}/{len(files)}", flush=True)

# ProGAN features + CLIP
gfiles = sorted([str(p) for p in GAN.glob("*.png")])
print(f"ProGAN images: {len(gfiles)}", flush=True)
gDCD = np.zeros((len(gfiles), 4)); gSPEC = np.zeros((len(gfiles), 4096)); gIMG = torch.zeros(len(gfiles), 3, 224, 224)
for i, p in enumerate(gfiles):
    gDCD[i], gSPEC[i], gIMG[i] = feats_and_img(p)
if GCACHE.exists():
    gX = np.load(GCACHE)["X"]
else:
    import open_clip
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai"); model = model.to(dev).eval()
    feats = []
    for s in range(0, len(gfiles), 64):
        batch = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in gfiles[s:s+64]]).to(dev)
        with torch.no_grad():
            e = model.encode_image(batch); e = e/e.norm(dim=-1, keepdim=True)
        feats.append(e.cpu().numpy())
    gX = np.concatenate(feats).astype(np.float32); np.savez(GCACHE, X=gX)
print("ProGAN CLIP features:", gX.shape, flush=True)

# shared split (same seed as eval_with_ci)
ridx = np.where(group == "real")[0]; rng.shuffle(ridx); kb = int(len(ridx)*0.6)
bank_r, test_r = ridx[:kb], ridx[kb:]
seen_tr = []
for g in SEEN:
    gi = np.where(group == g)[0]; rng.shuffle(gi); seen_tr += list(gi[:int(len(gi)*0.6)])
seen_tr = np.array(seen_tr)
tr_idx = np.concatenate([bank_r, seen_tr]); ytr = np.concatenate([np.zeros(len(bank_r)), np.ones(len(seen_tr))])
unseen = [g for g in sorted(set(group)) if g.startswith("fake__") and g not in SEEN]

# train detectors on diffusion
dcd_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(DCD[tr_idx], ytr)
spec_clf = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_depth=4, random_state=42).fit(SPEC[tr_idx], ytr)
clip_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(Xclip[tr_idx], ytr)
lw = LedoitWolf().fit(Xclip[bank_r]); cmean = Xclip[bank_r].mean(0); prec = lw.precision_.astype(np.float32)
torch.manual_seed(42)
net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT); net.fc = nn.Linear(net.fc.in_features, 2); net = net.to(dev)
opt = torch.optim.Adam(net.parameters(), lr=1e-4); lf = nn.CrossEntropyLoss()
tr = np.array(tr_idx)
for ep in range(EPOCHS):
    net.train(); perm = rng.permutation(len(tr))
    for s in range(0, len(tr), 32):
        b = tr[perm[s:s+32]]; yb = torch.tensor(ytr[perm[s:s+32]]).long().to(dev)
        opt.zero_grad(); loss = lf(net(IMG[b].to(dev)), yb); loss.backward(); opt.step()
net.eval()

def rn_score(imgs):
    out = []
    with torch.no_grad():
        for s in range(0, len(imgs), 128): out.append(torch.softmax(net(imgs[s:s+128].to(dev)), 1)[:, 1].cpu().numpy())
    return np.concatenate(out)

# score test_reals + ProGAN fakes
def auc_ci(s, y, n=1000):
    a = roc_auc_score(y, s); idx = np.arange(len(y)); b = [roc_auc_score(y[i], s[i]) for i in (rng.choice(idx, len(idx), True) for _ in range(n)) if len(set(y[i]))>1]
    return round(float(a),4), [round(float(np.percentile(b,2.5)),4), round(float(np.percentile(b,97.5)),4)]

tr_real = test_r; nR = len(tr_real); nF = len(gfiles)
y = np.concatenate([np.zeros(nR), np.ones(nF)])
scores = {
    "DCD-4 physics": np.concatenate([dcd_clf.predict_proba(DCD[tr_real])[:,1], dcd_clf.predict_proba(gDCD)[:,1]]),
    "2-D spectrum": np.concatenate([spec_clf.predict_proba(SPEC[tr_real])[:,1], spec_clf.predict_proba(gSPEC)[:,1]]),
    "Frozen-CLIP probe": np.concatenate([clip_clf.predict_proba(Xclip[tr_real])[:,1], clip_clf.predict_proba(gX)[:,1]]),
    "One-class CLIP": np.concatenate([np.einsum("ij,jk,ik->i", Xclip[tr_real]-cmean, prec, Xclip[tr_real]-cmean),
                                       np.einsum("ij,jk,ik->i", gX-cmean, prec, gX-cmean)]),
    "ResNet18": np.concatenate([rn_score(IMG[tr_real]), rn_score(gIMG)]),
}
# diffusion-unseen mean for reference
def diff_unseen(fn):
    a = []
    for g in unseen:
        gi = np.where(group == g)[0]; idx = np.concatenate([test_r, gi]); yy_ = np.concatenate([np.zeros(len(test_r)), np.ones(len(gi))])
        a.append(roc_auc_score(yy_, fn(idx)))
    return round(float(np.mean(a)), 4)
fns = {"DCD-4 physics": lambda i: dcd_clf.predict_proba(DCD[i])[:,1], "2-D spectrum": lambda i: spec_clf.predict_proba(SPEC[i])[:,1],
       "Frozen-CLIP probe": lambda i: clip_clf.predict_proba(Xclip[i])[:,1],
       "One-class CLIP": lambda i: np.einsum("ij,jk,ik->i", Xclip[i]-cmean, prec, Xclip[i]-cmean),
       "ResNet18": lambda i: rn_score(IMG[i])}

out = {"test": "train on diffusion (FLUX/SD3); test on ProGAN (GAN) vs synthbuster reals", "n_real": int(nR), "n_progan": int(nF), "methods": {}}
for m in scores:
    a, ci = auc_ci(scores[m], y)
    du = diff_unseen(fns[m])
    out["methods"][m] = {"progan_auc": a, "progan_ci": ci, "diffusion_unseen_mean": du}
    print(f"[{m:18s}] ProGAN(GAN) AUC={a} CI{ci}  | diffusion-unseen mean={du}", flush=True)
(_T.parent / "results_crossarch.json").write_text(json.dumps(out, indent=2))
print("saved -> bench/results_crossarch.json")
