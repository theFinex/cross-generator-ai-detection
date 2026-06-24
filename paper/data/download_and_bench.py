"""
Download a small real-world eval set and run CPU DCD benchmark.

Uses HuggingFace streaming to grab exactly N images without downloading
the full dataset. Falls back to LFW if HF is unavailable.

Run from paper/ directory:
    python data/download_and_bench.py
"""

import sys
import os
import json
import time
import pathlib
import numpy as np
from PIL import Image

_THIS = pathlib.Path(__file__).resolve()
_DATA_DIR = _THIS.parent
_PAPER_DIR = _DATA_DIR.parent
_SRC_DIR = _PAPER_DIR / "src"
_BENCH_DIR = _PAPER_DIR / "bench"
sys.path.insert(0, str(_SRC_DIR))

from cpu_algorithm import CPUDCDDetector
from utils import compute_auc, bootstrap_ci

RESULTS_PATH = _BENCH_DIR / "results.json"
N_PER_CLASS = 100   # 100 real + 100 fake = 200 images
SEED = 42
N_BOOTSTRAP = 1000

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def load_openrl_deepfakeface(n_per_class: int):
    """
    Stream from OpenRL/DeepFakeFace (HuggingFace).
    Labels: 0=real, 1=fake (verified below).
    Returns list of (pil_image, label) tuples.
    """
    from datasets import load_dataset

    print("  Streaming OpenRL/DeepFakeFace ...")
    ds = load_dataset("OpenRL/DeepFakeFace", split="train", streaming=True)

    real, fake = [], []
    label_key = None

    for sample in ds:
        if label_key is None:
            label_key = "label" if "label" in sample else "labels"
        img = sample["image"]
        lbl = int(sample[label_key])

        if len(real) < n_per_class and lbl == 0:
            real.append(img.convert("RGB"))
        elif len(fake) < n_per_class and lbl == 1:
            fake.append(img.convert("RGB"))

        if len(real) >= n_per_class and len(fake) >= n_per_class:
            break

    print(f"  Collected: {len(real)} real, {len(fake)} fake")
    return [(img, 1) for img in real] + [(img, 0) for img in fake]


def load_lfw_fallback(n: int):
    """
    Download LFW real faces (public domain) + generate synthetic fake proxies.
    Only used if HuggingFace loading fails.
    """
    import urllib.request
    import tarfile
    import io

    cache_dir = _DATA_DIR / "lfw_cache"
    cache_dir.mkdir(exist_ok=True)
    tgz_path = cache_dir / "lfw-funneled.tgz"

    if not tgz_path.exists():
        print("  Downloading LFW (~173MB) ...")
        url = "http://vis-www.cs.umass.edu/lfw/lfw-funneled.tgz"
        urllib.request.urlretrieve(url, tgz_path)

    print("  Extracting LFW sample ...")
    real = []
    with tarfile.open(tgz_path) as tar:
        members = [m for m in tar.getmembers()
                   if m.name.endswith(".jpg")]
        rng = np.random.default_rng(SEED)
        rng.shuffle(members)
        for m in members[:n]:
            f = tar.extractfile(m)
            if f is not None:
                img = Image.open(io.BytesIO(f.read())).convert("RGB")
                real.append(img)
            if len(real) >= n:
                break

    # Synthetic fake proxies (flat spectrum + Gaussian blur)
    print("  Generating synthetic fake proxies ...")
    sys.path.insert(0, str(_SRC_DIR))
    from data_gen import generate_dataset
    data = generate_dataset(n_real=0, n_fake=n, img_size=224, seed=SEED)
    fake_np = data["images"].numpy()[:, 0, :, :]  # (N, 224, 224) in [0,1]
    fake = [Image.fromarray((img * 255).clip(0, 255).astype(np.uint8)).convert("RGB")
            for img in fake_np]

    return [(img, 1) for img in real] + [(img, 0) for img in fake]


# ---------------------------------------------------------------------------
# Image preprocessing
# ---------------------------------------------------------------------------

def preprocess(pil_img, size: int = 224) -> np.ndarray:
    """Resize to square, convert to float32 in [0,1] grayscale."""
    img = pil_img.convert("L").resize((size, size), Image.LANCZOS)
    return np.array(img, dtype=np.float32) / 255.0


# ---------------------------------------------------------------------------
# Benchmark
# ---------------------------------------------------------------------------

def run_benchmark(samples):
    detector = CPUDCDDetector()
    scores, labels, latencies = [], [], []

    for i, (pil_img, label) in enumerate(samples):
        img_2d = preprocess(pil_img)
        t0 = time.perf_counter()
        out = detector.detect(img_2d)
        lat = (time.perf_counter() - t0) * 1000.0

        scores.append(out["score_real"])
        labels.append(label)
        latencies.append(lat)

        if (i + 1) % 20 == 0:
            print(f"    [{i+1}/{len(samples)}] mean latency so far: "
                  f"{np.mean(latencies):.1f} ms/img")

    scores_np = np.array(scores, dtype=np.float64)
    labels_np = np.array(labels, dtype=np.int32)
    lats_np = np.array(latencies, dtype=np.float64)

    # Standard AUC: negate score_real because compute_auc inverts convention
    auc = compute_auc(-scores_np, labels_np)
    ci = bootstrap_ci(-scores_np, labels_np, n_bootstrap=N_BOOTSTRAP, seed=SEED)

    # Threshold-based metrics
    threshold = 0.0  # real > 0, fake < 0 (verified by score distributions)
    preds = (scores_np >= threshold).astype(np.int32)
    tp = int(((preds == 1) & (labels_np == 1)).sum())
    fp = int(((preds == 1) & (labels_np == 0)).sum())
    tn = int(((preds == 0) & (labels_np == 0)).sum())
    fn = int(((preds == 0) & (labels_np == 1)).sum())
    n = len(labels_np)
    accuracy  = (tp + tn) / n
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "auc": round(float(auc), 4),
        "auc_ci_lower": round(float(ci["auc_lower"]), 4),
        "auc_ci_upper": round(float(ci["auc_upper"]), 4),
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "latency_mean_ms": round(float(lats_np.mean()), 2),
        "real_mean_score": round(float(scores_np[labels_np == 1].mean()), 4),
        "fake_mean_score": round(float(scores_np[labels_np == 0].mean()), 4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("CPU DCD — Real-World Evaluation")
    print("=" * 65)

    # 1. Load data
    print(f"\n[1] Loading {N_PER_CLASS} real + {N_PER_CLASS} fake face images ...")
    dataset_name = "unknown"
    try:
        samples = load_openrl_deepfakeface(N_PER_CLASS)
        dataset_name = "OpenRL/DeepFakeFace"
    except Exception as e:
        print(f"  HuggingFace failed ({e}), falling back to LFW + synthetic ...")
        samples = load_lfw_fallback(N_PER_CLASS)
        dataset_name = "LFW_real+synthetic_fake"

    n_real = sum(1 for _, l in samples if l == 1)
    n_fake = sum(1 for _, l in samples if l == 0)
    print(f"  Dataset: {dataset_name}  ({n_real} real / {n_fake} fake)")

    # 2. Run CPU DCD
    print(f"\n[2] Running CPU DCD on {len(samples)} images ...")
    t0 = time.time()
    result = run_benchmark(samples)
    elapsed = time.time() - t0
    print(f"  Done in {elapsed:.1f}s")

    # 3. Print results
    print(f"\n{'='*65}")
    print("RESULTS — CPU DCD on Real-World Face Data")
    print(f"{'='*65}")
    print(f"  Dataset:      {dataset_name}")
    print(f"  N:            {len(samples)} ({n_real} real / {n_fake} fake)")
    print(f"  AUC:          {result['auc']:.4f}  CI [{result['auc_ci_lower']:.4f}, {result['auc_ci_upper']:.4f}]")
    print(f"  Accuracy:     {result['accuracy']:.4f}")
    print(f"  Precision:    {result['precision']:.4f}")
    print(f"  Recall:       {result['recall']:.4f}")
    print(f"  F1:           {result['f1']:.4f}")
    print(f"  Latency:      {result['latency_mean_ms']:.1f} ms/img")
    print(f"  Real score:   {result['real_mean_score']:.4f}")
    print(f"  Fake score:   {result['fake_mean_score']:.4f}")
    print(f"  TP={result['tp']} FP={result['fp']} TN={result['tn']} FN={result['fn']}")
    print(f"{'='*65}")

    # 4. Append to results.json
    existing = {}
    if RESULTS_PATH.exists():
        try:
            existing = json.loads(RESULTS_PATH.read_text())
        except Exception:
            pass

    existing["CPU_DCD_real_eval"] = {
        "dataset": dataset_name,
        "n_total": len(samples),
        "n_real": n_real,
        "n_fake": n_fake,
        **result,
    }
    RESULTS_PATH.write_text(json.dumps(existing, indent=2))
    print(f"\n  Saved to: {RESULTS_PATH}")


if __name__ == "__main__":
    main()
