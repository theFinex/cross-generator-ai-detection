"""
Establish the cross-generator generalization gap on synthbuster-plus.

Protocol (leave-generators-out):
  - reals: 60% train / 40% test
  - SEEN generators: 60% train fakes / 40% in-distribution test fakes
  - UNSEEN generators: held out entirely -> cross-generator test
Train a ResNet18 on (train reals + seen-gen train fakes). Evaluate AUC on:
  - in-distribution  (test reals + seen-gen test fakes)
  - each UNSEEN generator separately (test reals + that generator's fakes)

The gap between in-distribution AUC and unseen-generator AUC is the real,
publishable problem a novel method must close.

Run: python bench/crossgen_gap.py [EPOCHS] [N_SEEN_GENERATORS]
Writes bench/results_crossgen_gap.json
"""
import sys, os, json, pathlib, time, random
_THIS = pathlib.Path(__file__).resolve()
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "synthbuster"
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 6
N_SEEN = int(sys.argv[2]) if len(sys.argv) > 2 else 3
random.seed(42)

import numpy as np
from PIL import Image
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.metrics import roc_auc_score, accuracy_score

dev = "cuda" if torch.cuda.is_available() else "cpu"
norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
tf_tr = transforms.Compose([transforms.Resize((224, 224)), transforms.RandomHorizontalFlip(), transforms.ToTensor(), norm])
tf_te = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), norm])


class ListDS(Dataset):
    def __init__(self, items, tf):  # items: list of (path, label)
        self.items, self.tf = items, tf
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]
        return self.tf(Image.open(p).convert("RGB")), y


def split(files, frac=0.6):
    files = list(files); random.shuffle(files)
    k = int(len(files)*frac); return files[:k], files[k:]


def main():
    gens = sorted([d.name.replace("fake__", "") for d in DATA.glob("fake__*")])
    reals = sorted((DATA/"real").glob("*.png"))
    print(f"generators: {gens}")
    print(f"reals: {len(reals)}  per-gen: " + ", ".join(f"{g}={len(list((DATA/('fake__'+g)).glob('*.png')))}" for g in gens))
    if len(gens) < N_SEEN + 1 or len(reals) < 50:
        print("ERROR: not enough generators or reals"); sys.exit(1)

    seen = gens[:N_SEEN]; unseen = gens[N_SEEN:]
    print(f"SEEN (train): {seen}\nUNSEEN (cross-gen test): {unseen}")

    real_tr, real_te = split(reals, 0.6)
    train_items = [(p, 0) for p in real_tr]
    test_in_items = [(p, 0) for p in real_te]
    for g in seen:
        gtr, gte = split((DATA/f"fake__{g}").glob("*.png"), 0.6)
        train_items += [(p, 1) for p in gtr]
        test_in_items += [(p, 1) for p in gte]

    print(f"train={len(train_items)}  test_in={len(test_in_items)}", flush=True)

    # train resnet18
    net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    net.fc = nn.Linear(net.fc.in_features, 2); net = net.to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-4); lossf = nn.CrossEntropyLoss()
    dl = DataLoader(ListDS(train_items, tf_tr), batch_size=32, shuffle=True, num_workers=0)
    for ep in range(EPOCHS):
        net.train(); t0 = time.perf_counter(); tot = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad(); l = lossf(net(x), y); l.backward(); opt.step(); tot += l.item()*len(x)
        print(f"  epoch {ep+1}/{EPOCHS} loss={tot/len(train_items):.4f} ({time.perf_counter()-t0:.0f}s)", flush=True)

    def evaluate(items):
        net.eval(); sc, ys = [], []
        with torch.no_grad():
            dl = DataLoader(ListDS(items, tf_te), batch_size=64, shuffle=False)
            for x, y in dl:
                p = torch.softmax(net(x.to(dev)), 1)[:, 1].cpu().numpy()
                sc.append(p); ys.append(y.numpy())
        sc = np.concatenate(sc); ys = np.concatenate(ys)
        # positive = fake (label 1); AUC of detecting fake
        return round(float(roc_auc_score(ys, sc)), 4), round(float(accuracy_score(ys, (sc >= .5).astype(int))), 4)

    res = {"seen": seen, "unseen": unseen, "in_distribution": {}, "cross_generator": {}}
    a, ac = evaluate(test_in_items); res["in_distribution"] = {"auc": a, "acc": ac}
    print(f"\nIN-DISTRIBUTION (seen gens) AUC={a:.4f} acc={ac:.3f}", flush=True)
    for g in unseen:
        items = [(p, 0) for p in real_te] + [(p, 1) for p in (DATA/f"fake__{g}").glob("*.png")]
        a, ac = evaluate(items); res["cross_generator"][g] = {"auc": a, "acc": ac}
        print(f"  UNSEEN {g:14s} AUC={a:.4f} acc={ac:.3f}", flush=True)

    aucs = [v["auc"] for v in res["cross_generator"].values()]
    res["mean_unseen_auc"] = round(float(np.mean(aucs)), 4)
    res["gap"] = round(res["in_distribution"]["auc"] - res["mean_unseen_auc"], 4)
    torch.save(net.state_dict(), _THIS.parent / "resnet18_crossgen.pt")
    (_THIS.parent / "results_crossgen_gap.json").write_text(json.dumps(res, indent=2))
    print(f"\nGAP: in-dist {res['in_distribution']['auc']:.3f} -> mean unseen {res['mean_unseen_auc']:.3f}  (drop {res['gap']:.3f})")
    print("saved -> bench/results_crossgen_gap.json")


if __name__ == "__main__":
    main()
