"""
CPU-only DCD benchmark — run from paper/ or paper/bench/ directory.

No GPU required. No pretrained weights. Pure classical signal processing.

Usage:
    cd "path/to/perfect-algo-dcd/paper"
    python bench/run_cpu_benchmark.py

Appends CPU_DCD results to bench/results.json (preserving prior neural DCD results).
"""

import sys
import os
import time
import json
import pathlib
import numpy as np

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_THIS = pathlib.Path(__file__).resolve()
_BENCH_DIR = _THIS.parent
_SRC_DIR = _BENCH_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data_gen import generate_dataset
from utils import compute_auc, bootstrap_ci, timer
from cpu_algorithm import (
    CPUDCDDetector,
    PSDRatioBaseline,
    NoiseCorrelationBaseline,
    NoiseUniformityBaseline,
)

RESULTS_PATH = _BENCH_DIR / "results.json"

SEED = 42
N_BOOTSTRAP = 1000
N_TEST = 200   # 200 images — runs in ~1 min on CPU

np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def run_detector(detector, images_np: np.ndarray, labels: np.ndarray):
    """
    Run CPUDCDDetector on all images. Returns (scores, latencies_ms).
    images_np: (N, H, W) float32 in [0,1]
    """
    scores, latencies = [], []
    for img in images_np:
        t0 = time.perf_counter()
        out = detector.detect(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        scores.append(out["score_real"])
    return np.array(scores), np.array(latencies)


def run_single_feature(score_fn, images_np: np.ndarray):
    """Run a single-feature baseline. score_fn(img_2d) → score_real."""
    scores, latencies = [], []
    for img in images_np:
        t0 = time.perf_counter()
        s = score_fn(img)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        scores.append(s)
    return np.array(scores), np.array(latencies)


def _youden_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Youden-optimal threshold where higher score = REAL (label=1)."""
    thresholds = np.unique(scores)
    best_j = -np.inf
    best_t = float(np.median(thresholds))
    n_pos = int((labels == 1).sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return best_t
    for t in thresholds:
        preds = (scores >= t).astype(np.int32)
        tpr = int(((preds == 1) & (labels == 1)).sum()) / n_pos
        fpr = int(((preds == 1) & (labels == 0)).sum()) / n_neg
        j = tpr - fpr
        if j > best_j:
            best_j, best_t = j, t
    return float(best_t)


def build_result(name, scores, labels, latencies):
    """
    scores : score_real — higher = more likely REAL.

    compute_auc(scores, labels) gives 1 - AUC_standard (descending-rank bug).
    We pass -scores to get AUC_standard directly.
    Threshold-based metrics use the original scores + correct Youden search.
    """
    # AUC — negate so higher = fake → compute_auc returns standard AUC
    auc = compute_auc(-scores, labels)
    ci = bootstrap_ci(-scores, labels, n_bootstrap=N_BOOTSTRAP, seed=SEED)

    # Threshold-based metrics — original scores, higher = real
    threshold = _youden_threshold(scores, labels)
    preds = (scores >= threshold).astype(np.int32)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    n = len(labels)
    accuracy  = (tp + tn) / n
    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "method": name,
        "auc": round(auc, 6),
        "auc_ci_lower": round(ci["auc_lower"], 6),
        "auc_ci_upper": round(ci["auc_upper"], 6),
        "accuracy": round(accuracy, 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "f1": round(f1, 6),
        "latency_mean_ms": round(float(latencies.mean()), 4),
        "latency_std_ms": round(float(latencies.std()), 4),
    }


def print_row(r):
    ci = f"[{r['auc_ci_lower']:.4f},{r['auc_ci_upper']:.4f}]"
    print(
        f"  {r['method']:<22} AUC={r['auc']:.4f}  CI={ci:<20}"
        f"  Acc={r['accuracy']:.4f}  F1={r['f1']:.4f}"
        f"  {r['latency_mean_ms']:.1f}ms/img"
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("CPU-only DCD Benchmark — synthetic proxy, seed=42")
    print(f"n_test={N_TEST}, n_bootstrap={N_BOOTSTRAP}")
    print("=" * 70)

    # 1. Generate test data
    print(f"\n[1] Generating {N_TEST} test images (seed={SEED})...")
    with timer() as t_gen:
        data = generate_dataset(n_real=N_TEST // 2, n_fake=N_TEST // 2,
                                img_size=224, seed=SEED)
    images_t = data["images"]   # (N, 1, 224, 224) float32
    labels = data["labels"].numpy()   # 1=real, 0=fake
    images_np = images_t.numpy()[:, 0, :, :]   # (N, 224, 224)
    print(f"    Done in {t_gen.elapsed_ms:.0f} ms  "
          f"({int((labels==1).sum())} real / {int((labels==0).sum())} fake)")

    # 2. Run CPU DCD
    print(f"\n[2] Running CPU-DCD on {N_TEST} images...")
    detector = CPUDCDDetector()
    with timer() as t_dcd:
        dcd_scores, dcd_lat = run_detector(detector, images_np, labels)
    print(f"    Done in {t_dcd.elapsed_ms/1000:.1f}s  "
          f"(mean {dcd_lat.mean():.1f} ms/img)")

    # 3. Run ablation baselines
    print(f"\n[3] Running single-feature ablation baselines...")
    psd_baseline = PSDRatioBaseline()
    nc_baseline = NoiseCorrelationBaseline()
    nu_baseline = NoiseUniformityBaseline()

    with timer() as t_psd:
        psd_scores, psd_lat = run_single_feature(psd_baseline.score, images_np)
    print(f"    PSDRatio      done in {t_psd.elapsed_ms/1000:.2f}s")

    with timer() as t_nc:
        nc_scores, nc_lat = run_single_feature(nc_baseline.score, images_np)
    print(f"    NoiseCorr     done in {t_nc.elapsed_ms/1000:.2f}s")

    with timer() as t_nu:
        nu_scores, nu_lat = run_single_feature(nu_baseline.score_real, images_np)
    print(f"    NoiseUniform  done in {t_nu.elapsed_ms/1000:.2f}s")

    # 4. Compute metrics
    print(f"\n[4] Computing metrics + {N_BOOTSTRAP}-sample bootstrap CIs...")
    dcd_result = build_result("CPU_DCD_v2", dcd_scores, labels, dcd_lat)
    psd_result = build_result("PSD_Ratio_only", psd_scores, labels, psd_lat)
    nc_result  = build_result("NoiseCorr_only", nc_scores, labels, nc_lat)
    nu_result  = build_result("NoiseUnif_only", nu_scores, labels, nu_lat)

    # 5. Print results
    print("\n" + "=" * 70)
    print("RESULTS")
    print("=" * 70)
    print_row(dcd_result)
    print("  --- ablation components ---")
    print_row(psd_result)
    print_row(nc_result)
    print_row(nu_result)
    print("=" * 70)

    # 6. Sample predictions for inspection
    print("\n[5] Sample score distributions (first 10 real, first 10 fake):")
    real_idx = np.where(labels == 1)[0][:10]
    fake_idx = np.where(labels == 0)[0][:10]
    print("  Real images  score_real:", np.round(dcd_scores[real_idx], 3))
    print("  Fake images  score_real:", np.round(dcd_scores[fake_idx], 3))
    print(f"\n  Real mean score: {dcd_scores[labels==1].mean():.4f}")
    print(f"  Fake mean score: {dcd_scores[labels==0].mean():.4f}")

    # 7. Load existing results.json and append
    existing = {}
    if RESULTS_PATH.exists():
        try:
            existing = json.loads(RESULTS_PATH.read_text())
        except Exception:
            pass

    # Preserve old neural DCD results, add CPU results
    output = {
        **existing,
        "CPU_DCD_v2": {
            "test_set": f"synthetic_proxy_seed{SEED}_n{N_TEST}",
            "n_test": N_TEST,
            **{k: v for k, v in dcd_result.items() if k != "method"},
            "ablation_components": {
                "PSD_Ratio_only": {k: v for k, v in psd_result.items() if k != "method"},
                "NoiseCorr_only": {k: v for k, v in nc_result.items() if k != "method"},
                "NoiseUnif_only": {k: v for k, v in nu_result.items() if k != "method"},
            },
        }
    }

    RESULTS_PATH.write_text(json.dumps(output, indent=2))
    print(f"\nResults appended to: {RESULTS_PATH}")
    print(f"\n=== FINAL AUC ===")
    print(f"  CPU_DCD_v2      {dcd_result['auc']:.4f}  CI [{dcd_result['auc_ci_lower']:.4f}, {dcd_result['auc_ci_upper']:.4f}]")
    print(f"  PSD_Ratio_only  {psd_result['auc']:.4f}")
    print(f"  NoiseCorr_only  {nc_result['auc']:.4f}")
    print(f"  NoiseUnif_only  {nu_result['auc']:.4f}")
    print(f"\n(For comparison: Neural DCD_v2 = 0.278, CLIPDetector = 0.651)")
    print("=" * 70)


if __name__ == "__main__":
    main()
