"""
DCD v2.0 Benchmark — run from paper/src/ directory:
    python ../bench/run_benchmark.py

Generates synthetic test data (seed=42), runs MultiScaleDCD + 3 baselines,
computes AUC / accuracy / precision / recall / F1 / latency with 1000-sample
bootstrap CIs, prints comparison table, saves results.json.
"""

import sys
import os
import time
import json
import pathlib
import numpy as np
import torch

# ---------------------------------------------------------------------------
# Path setup — allow running from paper/src/ or paper/bench/
# ---------------------------------------------------------------------------
_THIS = pathlib.Path(__file__).resolve()
_BENCH_DIR = _THIS.parent
_SRC_DIR = _BENCH_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from data_gen import generate_train_val_test
from utils import compute_metrics, bootstrap_ci, timer
from algorithm import MultiScaleDCD, SyntheticBaselines

RESULTS_PATH = _BENCH_DIR / "results.json"

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SEED = 42
N_BOOTSTRAP = 1000
BATCH_SIZE = 4          # images per forward call (memory-friendly on CPU)
N_TEST_CAP = 100        # cap test set for CPU feasibility (~7 min); set None for full 1000

torch.manual_seed(SEED)
np.random.seed(SEED)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_3ch(images: torch.Tensor) -> torch.Tensor:
    """Convert (N,1,H,W) grayscale to (N,3,H,W) by repeating channel."""
    if images.shape[1] == 1:
        return images.repeat(1, 3, 1, 1)
    return images


def run_dcd(model: MultiScaleDCD, images: torch.Tensor) -> tuple:
    """
    Run MultiScaleDCD image-by-image (B=1) to get per-image scores.
    Returns (scores_np, latencies_ms).
    DCD p_fake is already probability of being FAKE (=0 label).
    We invert to get score for REAL label (=1), consistent with utils.compute_metrics.
    """
    scores = []
    latencies = []
    model.eval()
    with torch.no_grad():
        for i in range(len(images)):
            img = images[i:i+1]   # (1, 3, H, W)
            t0 = time.perf_counter()
            result = model(img)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            # p_fake → score_real = 1 - p_fake
            scores.append(1.0 - float(result["p_fake"]))
    return np.array(scores, dtype=np.float64), np.array(latencies, dtype=np.float64)


def run_baseline_batched(score_fn, images: torch.Tensor) -> tuple:
    """
    Run a baseline score function in batches.
    Returns (scores_np, latencies_ms).
    Baseline .score() returns p_fake; invert to score_real = 1 - p_fake.
    """
    scores = []
    latencies = []
    n = len(images)
    with torch.no_grad():
        for start in range(0, n, BATCH_SIZE):
            batch = images[start:start + BATCH_SIZE]
            t0 = time.perf_counter()
            raw = score_fn(batch)
            elapsed = (time.perf_counter() - t0) * 1000.0
            per_img = elapsed / len(raw)
            for s in raw:
                scores.append(1.0 - float(s))
                latencies.append(per_img)
    return np.array(scores, dtype=np.float64), np.array(latencies, dtype=np.float64)


def build_method_result(name: str, scores: np.ndarray, labels: np.ndarray,
                         latencies: np.ndarray) -> dict:
    metrics = compute_metrics(scores, labels)
    ci = bootstrap_ci(scores, labels, n_bootstrap=N_BOOTSTRAP, seed=SEED)
    return {
        "method": name,
        "auc": round(metrics["auc"], 6),
        "auc_ci_lower": round(ci["auc_lower"], 6),
        "auc_ci_upper": round(ci["auc_upper"], 6),
        "accuracy": round(metrics["accuracy"], 6),
        "precision": round(metrics["precision"], 6),
        "recall": round(metrics["recall"], 6),
        "f1": round(metrics["f1"], 6),
        "latency_mean_ms": round(float(latencies.mean()), 4),
        "latency_std_ms": round(float(latencies.std()), 4),
    }


def print_table(dcd_result: dict, baseline_results: dict) -> None:
    header = f"{'Method':<18} {'AUC':>8} {'95% CI':>18} {'Acc':>8} {'Prec':>8} {'Rec':>8} {'F1':>8} {'Lat(ms)':>10}"
    sep = "-" * len(header)
    print("\n" + sep)
    print(header)
    print(sep)

    def _row(r):
        ci_str = f"[{r['auc_ci_lower']:.4f},{r['auc_ci_upper']:.4f}]"
        return (
            f"{r['method']:<18} "
            f"{r['auc']:>8.4f} "
            f"{ci_str:>18} "
            f"{r['accuracy']:>8.4f} "
            f"{r['precision']:>8.4f} "
            f"{r['recall']:>8.4f} "
            f"{r['f1']:>8.4f} "
            f"{r['latency_mean_ms']:>10.2f}"
        )

    print(_row(dcd_result))
    for name, res in baseline_results.items():
        print(_row(res))
    print(sep + "\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 65)
    print("DCD v2.0 Benchmark — synthetic proxy test, seed=42")
    print("=" * 65)

    # 1. Generate data
    print("\n[1] Generating synthetic data (seed=42)...")
    with timer() as t_gen:
        splits = generate_train_val_test(seed=SEED)
    test_split = splits["test"]
    images_raw = test_split["images"]   # (1000, 1, 224, 224)
    labels = test_split["labels"].numpy()  # 1=REAL, 0=FAKE
    images = _to_3ch(images_raw)           # (1000, 3, 224, 224)

    # Cap for CPU feasibility (~4s/img × 1000 = 73h; cap at 100 = ~7 min)
    if N_TEST_CAP is not None and len(images) > N_TEST_CAP:
        images = images[:N_TEST_CAP]
        labels = labels[:N_TEST_CAP]
    n_test = len(images)
    n_real = int((labels == 1).sum())
    n_fake = int((labels == 0).sum())
    print(f"    Generated {n_test} images ({n_real} real, {n_fake} fake) in {t_gen.elapsed_ms:.0f} ms")

    # 2. Build models
    print("\n[2] Building MultiScaleDCD and baselines...")
    with timer() as t_build:
        dcd_model = MultiScaleDCD().eval()
        baselines = SyntheticBaselines()
    print(f"    Built in {t_build.elapsed_ms:.0f} ms")

    # 3. Run DCD
    print(f"\n[3] Running MultiScaleDCD on {n_test} images (1 at a time, CPU)...")
    print("    (this may take a few minutes on CPU)")
    with timer() as t_dcd:
        dcd_scores, dcd_latencies = run_dcd(dcd_model, images)
    print(f"    Done in {t_dcd.elapsed_ms/1000:.1f}s  |  mean latency {dcd_latencies.mean():.1f} ms/img")

    # 4. Run baselines
    print(f"\n[4] Running baselines on {n_test} images (batch={BATCH_SIZE})...")
    baseline_scores = {}
    baseline_latencies = {}
    for name, score_fn in [
        ("CLIPDetector", baselines.clip_detector.score),
        ("DIRELite",     baselines.dire_lite.score),
        ("ArtifactCNN",  baselines.artifact_cnn.score),
    ]:
        print(f"    {name}...", end=" ", flush=True)
        with timer() as t_bl:
            sc, lat = run_baseline_batched(score_fn, images)
        baseline_scores[name] = sc
        baseline_latencies[name] = lat
        print(f"done in {t_bl.elapsed_ms/1000:.1f}s  |  mean {lat.mean():.1f} ms/img")

    # 5. Compute metrics + bootstrap CIs
    print(f"\n[5] Computing metrics + {N_BOOTSTRAP}-sample bootstrap CIs...")
    with timer() as t_metrics:
        dcd_result = build_method_result("DCD_v2", dcd_scores, labels, dcd_latencies)
        bl_results = {
            name: build_method_result(name, baseline_scores[name], labels, baseline_latencies[name])
            for name in ("CLIPDetector", "DIRELite", "ArtifactCNN")
        }
    print(f"    Done in {t_metrics.elapsed_ms:.0f} ms")

    # 6. Print table
    print_table(dcd_result, bl_results)

    # 7. Save results.json
    output = {
        "method": "DCD_v2",
        "test_set": f"synthetic_proxy_seed42_n{n_test}",
        "n_test": n_test,
        "auc": dcd_result["auc"],
        "auc_ci_lower": dcd_result["auc_ci_lower"],
        "auc_ci_upper": dcd_result["auc_ci_upper"],
        "accuracy": dcd_result["accuracy"],
        "precision": dcd_result["precision"],
        "recall": dcd_result["recall"],
        "f1": dcd_result["f1"],
        "latency_mean_ms": dcd_result["latency_mean_ms"],
        "latency_std_ms": dcd_result["latency_std_ms"],
        "baselines": {
            name: {
                "auc": bl_results[name]["auc"],
                "auc_ci_lower": bl_results[name]["auc_ci_lower"],
                "auc_ci_upper": bl_results[name]["auc_ci_upper"],
                "accuracy": bl_results[name]["accuracy"],
                "precision": bl_results[name]["precision"],
                "recall": bl_results[name]["recall"],
                "f1": bl_results[name]["f1"],
                "latency_mean_ms": bl_results[name]["latency_mean_ms"],
                "latency_std_ms": bl_results[name]["latency_std_ms"],
            }
            for name in ("CLIPDetector", "DIRELite", "ArtifactCNN")
        },
    }

    RESULTS_PATH.write_text(json.dumps(output, indent=2))
    print(f"Results saved to: {RESULTS_PATH}")
    print("\n=== AUC SUMMARY ===")
    print(f"  DCD_v2       AUC = {dcd_result['auc']:.4f}  CI [{dcd_result['auc_ci_lower']:.4f}, {dcd_result['auc_ci_upper']:.4f}]")
    for name in ("CLIPDetector", "DIRELite", "ArtifactCNN"):
        r = bl_results[name]
        print(f"  {name:<14} AUC = {r['auc']:.4f}  CI [{r['auc_ci_lower']:.4f}, {r['auc_ci_upper']:.4f}]")
    print("=" * 65)


if __name__ == "__main__":
    main()
