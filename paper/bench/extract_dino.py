"""Extract frozen DINOv2 ViT-L/14 CLS features for all synthbuster images,
aligned with the CLIP cache order. Cache -> bench/dino_features.npz."""
import os, sys, pathlib
import numpy as np
from PIL import Image
import torch, timm
from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

_T = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
OUT = _T.parent / "dino_features.npz"
dev = "cuda" if torch.cuda.is_available() else "cpu"

buckets = ["real"] + sorted([d.name for d in DATA.glob("fake__*")])
files, group = [], []
for b in buckets:
    for f in sorted((DATA/b).glob("*.png")):
        files.append(str(f)); group.append(b)
print(f"{len(files)} images", flush=True)

model = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0).to(dev).eval()
cfg = resolve_data_config({}, model=model)
tf = create_transform(**cfg)
print("dino loaded; input", cfg.get("input_size"), flush=True)

X = np.zeros((len(files), model.num_features), dtype=np.float32)
batch, idx = [], []
def flush(batch, idx):
    with torch.no_grad():
        x = torch.stack(batch).to(dev)
        e = model(x)
        e = e / e.norm(dim=-1, keepdim=True)
    X[idx] = e.cpu().numpy()
for i, p in enumerate(files):
    batch.append(tf(Image.open(p).convert("RGB"))); idx.append(i)
    if len(batch) == 64:
        flush(batch, idx); batch, idx = [], []
        if (i+1) % 640 == 0: print(f"  {i+1}/{len(files)}", flush=True)
if batch: flush(batch, idx)
np.savez(OUT, X=X, groups=np.array(group))
print("saved", OUT, X.shape, flush=True)
