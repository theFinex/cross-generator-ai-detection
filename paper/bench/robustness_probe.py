"""
Measure the trained ResNet18's robustness to common real-world perturbations.
This defines the *real, attackable gap* for a novel method: detectors that ace
clean test sets often collapse under JPEG recompression / resize / blur.

Loads bench/resnet18_dcd.pt, evaluates on the official test split under each
perturbation. No new data needed. Writes bench/results_robustness.json.
"""
import sys, os, io, json, pathlib
_THIS = pathlib.Path(__file__).resolve()
ROOT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "jamiewithofs_deepfake_and_real_images"

import numpy as np
from PIL import Image, ImageFilter
import torch, torch.nn as nn
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, accuracy_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
to_t = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])

PERTURBS = {
    "clean":        lambda im: im,
    "jpeg_q70":     lambda im: _jpeg(im, 70),
    "jpeg_q40":     lambda im: _jpeg(im, 40),
    "jpeg_q25":     lambda im: _jpeg(im, 25),
    "resize_0.5x":  lambda im: im.resize((im.width//2, im.height//2)).resize(im.size),
    "blur_1.0":     lambda im: im.filter(ImageFilter.GaussianBlur(1.0)),
}

def _jpeg(im, q):
    b = io.BytesIO(); im.convert("RGB").save(b, "JPEG", quality=q); b.seek(0)
    return Image.open(b).convert("RGB")

def load_model():
    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    net.load_state_dict(torch.load(_THIS.parent / "resnet18_dcd.pt", map_location=dev))
    return net.to(dev).eval()

def main():
    net = load_model()
    # gather test files with labels (real=1)
    items = []
    for cls, lab in [("real", 1), ("fake", 0)]:
        for p in sorted((ROOT/"test"/cls).glob("*.png")):
            items.append((p, lab))
    print(f"test images: {len(items)}", flush=True)

    results = {}
    for pname, fn in PERTURBS.items():
        scores, ys = [], []
        with torch.no_grad():
            batch, labs = [], []
            for p, lab in items:
                im = Image.open(p).convert("RGB")
                im = fn(im)
                batch.append(to_t(im)); labs.append(lab)
                if len(batch) == 64:
                    x = torch.stack(batch).to(dev)
                    pr = torch.softmax(net(x), 1)[:, 1].cpu().numpy()  # P(real)
                    scores.append(pr); ys.extend(labs); batch, labs = [], []
            if batch:
                x = torch.stack(batch).to(dev)
                pr = torch.softmax(net(x), 1)[:, 1].cpu().numpy()
                scores.append(pr); ys.extend(labs)
        s = np.concatenate(scores); y = np.array(ys)
        auc = roc_auc_score(y, s); acc = accuracy_score(y, (s >= 0.5).astype(int))
        results[pname] = {"auc": round(float(auc), 4), "accuracy": round(float(acc), 4)}
        print(f"  {pname:12s} AUC={auc:.4f}  acc={acc:.3f}", flush=True)

    (_THIS.parent / "results_robustness.json").write_text(json.dumps(results, indent=2))
    clean = results["clean"]["auc"]
    worst = min(results.values(), key=lambda r: r["auc"])
    print(f"\nclean AUC {clean:.3f} -> worst {worst['auc']:.3f}  (drop {clean-worst['auc']:.3f})")
    print("saved -> bench/results_robustness.json")

if __name__ == "__main__":
    main()
