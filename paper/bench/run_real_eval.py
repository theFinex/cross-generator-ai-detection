"""
Honest real-data evaluation of the training-free CPU DCD detector.

Loads real + AI-generated PNGs from <Downloads>/dcd_data/{real,fake}, runs the
CPUDCDDetector on each (center-crop 256x256 grayscale -> [0,1]; center-crop
preserves native noise/frequency statistics that resampling would destroy),
and reports AUC + bootstrap CI for the full detector AND each individual feature.

Run:  python bench/run_real_eval.py [MAX_PER_CLASS]
Writes: bench/results_real.json
"""
import sys, os, json, pathlib, time

_THIS = pathlib.Path(__file__).resolve()
_PAPER = _THIS.parent.parent
sys.path.insert(0, str(_PAPER / "src"))

import numpy as np
from PIL import Image
from cpu_algorithm import CPUDCDDetector
from utils import compute_auc, compute_metrics, bootstrap_ci

MAX_PER_CLASS = int(sys.argv[1]) if len(sys.argv) > 1 else 100000
SLUG = sys.argv[2] if len(sys.argv) > 2 else "jamiewithofs_deepfake_and_real_images"
DATA = pathlib.Path(os.path.expanduser("~")) / "Downloads" / "dcd_data" / SLUG
CROP = 256


def load_gray_crop(path, size=CROP):
    """Load -> grayscale -> center-crop size x size (resize up only if smaller) -> [0,1]."""
    img = Image.open(path).convert("L")
    w, h = img.size
    if min(w, h) < size:
        scale = size / min(w, h)
        img = img.resize((int(round(w * scale)), int(round(h * scale))), Image.LANCZOS)
        w, h = img.size
    left = (w - size) // 2
    top = (h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.float64) / 255.0


def collect(cls):
    d = DATA / cls
    files = sorted(d.glob("*.png"))[:MAX_PER_CLASS]
    return files


def main():
    det = CPUDCDDetector()
    real_files = collect("real")
    fake_files = collect("fake")
    print(f"real: {len(real_files)}  fake: {len(fake_files)}  (crop {CROP}x{CROP})", flush=True)
    if not real_files or not fake_files:
        print("ERROR: no images found. Run data/download_real_data.py first.")
        sys.exit(1)

    rows = []          # (label, score_real, feature dict)
    labels = []
    t0 = time.perf_counter()
    for cls, files, lab in [("real", real_files, 1), ("fake", fake_files, 0)]:
        for k, f in enumerate(files):
            try:
                img = load_gray_crop(f)
                out = det.detect(img)
            except Exception as e:
                print("  skip", f.name, type(e).__name__, str(e)[:50], flush=True)
                continue
            rows.append(out)
            labels.append(lab)
            if (k + 1) % 200 == 0:
                print(f"  {cls}: {k+1}/{len(files)}", flush=True)
    elapsed = time.perf_counter() - t0
    labels = np.array(labels, dtype=np.int32)
    n = len(labels)
    lat_ms = elapsed / max(n, 1) * 1000.0

    def col(key):
        return np.array([r[key] for r in rows], dtype=np.float64)

    score_real = col("score_real")

    # full detector
    metrics = compute_metrics(score_real, labels)
    ci = bootstrap_ci(score_real, labels, n_bootstrap=1000, seed=42)

    # per-feature discriminative AUC (raw feature as "score for real";
    # AUC<0.5 means the feature is higher for FAKE, which is still signal)
    feat_keys = ["psd_ratio_feature", "noise_signal_corr",
                 "noise_uniformity", "mid_freq_ratio",
                 "physics_regularity", "generator_regularity"]
    feat_auc = {}
    for key in feat_keys:
        a = compute_auc(col(key), labels)
        feat_auc[key] = {"auc": round(a, 4),
                         "directional_auc": round(max(a, 1 - a), 4),
                         "higher_in": "real" if a >= 0.5 else "fake"}

    result = {
        "dataset": SLUG,
        "n_total": int(n),
        "n_real": int((labels == 1).sum()),
        "n_fake": int((labels == 0).sum()),
        "crop": CROP,
        "latency_ms_per_image": round(lat_ms, 3),
        "full_detector": {
            "auc": round(metrics["auc"], 4),
            "auc_ci95": [round(ci["auc_lower"], 4), round(ci["auc_upper"], 4)],
            "accuracy": round(metrics["accuracy"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
        },
        "per_feature": feat_auc,
    }

    out_path = _THIS.parent / "results_real.json"
    out_path.write_text(json.dumps(result, indent=2))

    print("\n" + "=" * 60)
    print("CPU DCD — REAL DATA RESULTS")
    print("=" * 60)
    print(f"n={n}  ({result['n_real']} real / {result['n_fake']} fake)   {lat_ms:.2f} ms/img")
    fd = result["full_detector"]
    print(f"FULL DETECTOR AUC = {fd['auc']:.4f}  CI95 {fd['auc_ci95']}   acc={fd['accuracy']:.3f}  F1={fd['f1']:.3f}")
    print("\nPer-feature discriminative AUC (which physics hypothesis holds):")
    for k, v in feat_auc.items():
        print(f"  {k:22s} auc={v['auc']:.3f}  (|disc|={v['directional_auc']:.3f}, higher in {v['higher_in']})")
    print(f"\nsaved -> {out_path}")


if __name__ == "__main__":
    main()
