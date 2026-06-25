"""
Build a cross-generator benchmark from ELSA_D3 (leave-generators-out).

Each row has the real image (url) + 4 generated versions from 4 generators:
  gen0 DeepFloyd-IF, gen1 SD1.4, gen2 SD2.1, gen3 SDXL.

Protocol (tests generalization to UNSEEN generators):
  TRAIN fakes: gen0 (DeepFloyd) + gen1 (SD1.4)
  TEST  fakes: gen2 (SD2.1)     + gen3 (SDXL)
Reals come from each row's url; train/test rows are DISJOINT (no shared reals).
Everything center-cropped + resized to 256 (removes the resolution confound).

Out: <Downloads>/dcd_data/elsa_crossgen/{train,test}/{real,fake}/*.png
Run: python data/build_elsa_crossgen.py [N_TRAIN_PER_CLASS] [N_TEST_PER_CLASS]
"""
import sys, os, io, json, pathlib, urllib.request, ssl

N_TR = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_TE = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
OUT = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / "elsa_crossgen"
for sp in ("train", "test"):
    for c in ("real", "fake"):
        (OUT / sp / c).mkdir(parents=True, exist_ok=True)

from datasets import load_dataset
from PIL import Image
ssl._create_default_https_context = ssl._create_unverified_context

def norm(img, size=256):
    img = img.convert("RGB"); w, h = img.size
    s = min(w, h); l, t = (w - s)//2, (h - s)//2
    return img.crop((l, t, l+s, t+s)).resize((size, size), Image.LANCZOS)

def get_real(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=6) as r:
        return Image.open(io.BytesIO(r.read()))

ds = load_dataset("elsaEU/ELSA_D3", split="train", streaming=True)

cnt = {"train_real": 0, "train_fake": 0, "test_real": 0, "test_fake": 0}
phase = "train"   # fill train first, then test
for ex in ds:
    if phase == "train" and cnt["train_real"] >= N_TR and cnt["train_fake"] >= N_TR:
        phase = "test"
    if phase == "test" and cnt["test_real"] >= N_TE and cnt["test_fake"] >= N_TE:
        break
    realk, faked = (f"{phase}_real", f"{phase}_fake")
    gens = ("image_gen0", "image_gen1") if phase == "train" else ("image_gen2", "image_gen3")
    capR = N_TR if phase == "train" else N_TE
    # real (from url)
    if cnt[realk] < capR:
        try:
            r = norm(get_real(ex["url"]))
            r.save(OUT / phase / "real" / f"real_{cnt[realk]:05d}.png"); cnt[realk] += 1
        except Exception:
            pass
    # fakes (2 generators for this split)
    if cnt[faked] < capR:
        for g in gens:
            if cnt[faked] >= capR:
                break
            try:
                im = ex[g]
                if im is None:
                    continue
                norm(im).save(OUT / phase / "fake" / f"fake_{cnt[faked]:05d}.png"); cnt[faked] += 1
            except Exception:
                pass
    tot = sum(cnt.values())
    if tot % 200 == 0:
        print(f"  {cnt}", flush=True)

(OUT / "manifest.json").write_text(json.dumps({
    "dataset": "elsaEU/ELSA_D3",
    "protocol": "train fakes = DeepFloyd-IF + SD1.4 ; test fakes = SD2.1 + SDXL (unseen)",
    "counts": cnt, "size": 256}, indent=2))
print("\nDONE:", json.dumps(cnt), flush=True)
