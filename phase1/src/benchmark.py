"""
DCD Benchmark Harness — Phase 1

Runs DCD + 3 baselines on synthetic data.
Reports AUC (estimated via score distributions), latency, and a
cross-generator proxy test (train on GAN scores, test on diffusion scores).

Usage:
    python benchmark.py
    python benchmark.py --n 200 --batch 8 --device cuda
"""

from __future__ import annotations

import argparse
import time
import math
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F

from algorithm import DCDDetector, MultiScaleDCD
from baselines import CLIPDetector, DIRE_Lite, ArtifactCNN


# ---------------------------------------------------------------------------
# Synthetic data generation
# ---------------------------------------------------------------------------

def _make_real_batch(n: int, size: int = 224) -> torch.Tensor:
    """Simulate real images: low-frequency structure + noise (no global context)."""
    torch.manual_seed(1)
    imgs = torch.randn(n, 3, size, size)
    # Add spatially correlated structure (real-world-like)
    blur = F.avg_pool2d(imgs, kernel_size=15, stride=1, padding=7)
    return (imgs * 0.3 + blur * 0.7).clamp(-1, 1)


def _make_fake_gan_batch(n: int, size: int = 224) -> torch.Tensor:
    """Simulate GAN-generated images: global coherence + spectral artifacts."""
    torch.manual_seed(2)
    z = torch.randn(n, 3, size // 8, size // 8)
    # Upsample = global context spread (characteristic of GAN decoders)
    imgs = F.interpolate(z, size=(size, size), mode="bilinear", align_corners=False)
    noise = torch.randn_like(imgs) * 0.05
    return (imgs + noise).clamp(-1, 1)


def _make_fake_diffusion_batch(n: int, size: int = 224) -> torch.Tensor:
    """Simulate diffusion-generated images: smoother spectrum than GANs."""
    torch.manual_seed(3)
    z = torch.randn(n, 3, size // 4, size // 4)
    imgs = F.interpolate(z, size=(size, size), mode="bicubic", align_corners=False)
    smooth = F.avg_pool2d(imgs, kernel_size=5, stride=1, padding=2)
    return (smooth * 0.8 + torch.randn_like(smooth) * 0.1).clamp(-1, 1)


# ---------------------------------------------------------------------------
# AUC estimation from score distributions
# ---------------------------------------------------------------------------

def estimate_auc(real_scores: List[float], fake_scores: List[float]) -> float:
    """Wilcoxon-Mann-Whitney AUC estimator.

    AUC = P(score_fake > score_real) assuming higher score → more fake.
    Runs in O(n_real * n_fake) — fine for benchmark sizes.
    """
    n_r = len(real_scores)
    n_f = len(fake_scores)
    if n_r == 0 or n_f == 0:
        return 0.5
    wins = sum(
        1 + 0.5 * (f == r) if f > r else (0.5 if f == r else 0)
        for f in fake_scores
        for r in real_scores
    )
    return wins / (n_r * n_f)


# ---------------------------------------------------------------------------
# Single detector evaluation
# ---------------------------------------------------------------------------

def evaluate_detector(
    model: torch.nn.Module,
    real_data: torch.Tensor,
    fake_data: torch.Tensor,
    batch_size: int,
    device: torch.device,
    score_key: str = "score",
) -> Dict:
    """
    Returns dict: auc, latency_ms_mean, latency_ms_p95,
                   real_scores, fake_scores.
    """
    model = model.to(device).eval()
    real_scores, fake_scores, latencies = [], [], []

    def run_batches(data: torch.Tensor, store: List[float]) -> None:
        for i in range(0, len(data), batch_size):
            batch = data[i : i + batch_size].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - t0) * 1000
            latencies.append(elapsed_ms / len(batch))  # per-image
            score = out.get(score_key, out.get("dcd_score", out.get("p_fake")))
            store.append(score.item())

    run_batches(real_data, real_scores)
    run_batches(fake_data, fake_scores)

    auc = estimate_auc(real_scores, fake_scores)
    latencies_sorted = sorted(latencies)
    p95_idx = max(0, int(0.95 * len(latencies_sorted)) - 1)

    return {
        "auc": auc,
        "latency_ms_mean": sum(latencies) / len(latencies),
        "latency_ms_p95": latencies_sorted[p95_idx],
        "real_scores": real_scores,
        "fake_scores": fake_scores,
    }


# ---------------------------------------------------------------------------
# Cross-generator proxy test
# ---------------------------------------------------------------------------

def cross_generator_test(
    model: torch.nn.Module,
    gan_fake: torch.Tensor,
    diffusion_fake: torch.Tensor,
    real: torch.Tensor,
    batch_size: int,
    device: torch.device,
    score_key: str = "score",
) -> Dict:
    """Evaluate AUC on GAN fakes and diffusion fakes separately.
    Proxy for generalisation across generator families (ADD §3.3 diversity req).
    """
    real_scores: List[float] = []
    model = model.to(device).eval()

    for batch in (real[i : i + batch_size] for i in range(0, len(real), batch_size)):
        with torch.no_grad():
            out = model(batch.to(device))
        s = out.get(score_key, out.get("dcd_score", out.get("p_fake")))
        real_scores.append(s.item())

    def fake_auc(fake_data: torch.Tensor) -> float:
        fscores: List[float] = []
        for batch in (fake_data[i : i + batch_size] for i in range(0, len(fake_data), batch_size)):
            with torch.no_grad():
                out = model(batch.to(device))
            s = out.get(score_key, out.get("dcd_score", out.get("p_fake")))
            fscores.append(s.item())
        return estimate_auc(real_scores, fscores)

    return {
        "auc_vs_gan": fake_auc(gan_fake),
        "auc_vs_diffusion": fake_auc(diffusion_fake),
    }


# ---------------------------------------------------------------------------
# Table printer
# ---------------------------------------------------------------------------

def _bar(auc: float, width: int = 20) -> str:
    filled = int(round(auc * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def print_table(results: Dict[str, Dict]) -> None:
    col_w = 18
    headers = ["Detector", "AUC", "AUC bar", "Lat mean(ms)", "Lat P95(ms)", "AUC GAN", "AUC Diff"]
    sep = "-" * (col_w * len(headers) + 2)

    print("\n" + sep)
    header_line = "  ".join(h.ljust(col_w) for h in headers)
    print(header_line)
    print(sep)

    for name, r in results.items():
        row = [
            name.ljust(col_w),
            f"{r['auc']:.4f}".ljust(col_w),
            _bar(r["auc"]).ljust(col_w),
            f"{r['latency_ms_mean']:.1f}".ljust(col_w),
            f"{r['latency_ms_p95']:.1f}".ljust(col_w),
            f"{r.get('auc_vs_gan', float('nan')):.4f}".ljust(col_w),
            f"{r.get('auc_vs_diffusion', float('nan')):.4f}".ljust(col_w),
        ]
        print("  ".join(row))

    print(sep)
    print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="DCD benchmark harness")
    parser.add_argument("--n", type=int, default=50,
                        help="Number of real and fake images each (default 50)")
    parser.add_argument("--batch", type=int, default=4,
                        help="Batch size (default 4)")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Device: cpu or cuda (default cpu)")
    parser.add_argument("--size", type=int, default=224,
                        help="Image spatial size (default 224)")
    parser.add_argument("--multiscale", action="store_true",
                        help="Also benchmark MultiScaleDCD (slower)")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"\nBenchmark config: n={args.n}  batch={args.batch}  device={device}  size={args.size}")

    # --- Data ---
    real_data = _make_real_batch(args.n, args.size)
    gan_data = _make_fake_gan_batch(args.n, args.size)
    diff_data = _make_fake_diffusion_batch(args.n, args.size)
    # Mix GAN + diffusion as primary fake pool (half/half)
    half = args.n // 2
    fake_data = torch.cat([gan_data[:half], diff_data[:half]], dim=0)

    print(f"Data: {len(real_data)} real, {len(fake_data)} fake ({half} GAN + {half} diffusion)")

    # --- Models ---
    models = {
        "DCD": (DCDDetector(), "dcd_score"),
        "CLIPDetector": (CLIPDetector(), "score"),
        "DIRE_Lite": (DIRE_Lite(), "score"),
        "ArtifactCNN": (ArtifactCNN(), "score"),
    }
    if args.multiscale:
        models["MultiScaleDCD"] = (MultiScaleDCD(), "dcd_score")

    all_results: Dict[str, Dict] = {}

    for name, (model, skey) in models.items():
        print(f"  Running {name}...", end="", flush=True)
        t_start = time.perf_counter()
        res = evaluate_detector(model, real_data, fake_data, args.batch, device, skey)
        cross = cross_generator_test(model, gan_data, diff_data, real_data, args.batch, device, skey)
        elapsed = time.perf_counter() - t_start
        print(f" done ({elapsed:.1f}s)")
        all_results[name] = {**res, **cross}

    # --- Print comparison table ---
    print_table(all_results)

    # --- Notes ---
    print("Notes:")
    print("  AUC is estimated via the Wilcoxon-Mann-Whitney statistic on synthetic distributions.")
    print("  Synthetic data has NO real signal — scores reflect random-weight baselines.")
    print("  AUC ~ 0.5 is expected until models are trained on real data.")
    print("  Latency measured per-image on synthetic batches (CPU/CUDA).")
    print("  Cross-generator columns show AUC split by GAN vs. diffusion fakes.")
    print("  Replace _make_*_batch() functions with real datasets for meaningful AUC.")


if __name__ == "__main__":
    main()
