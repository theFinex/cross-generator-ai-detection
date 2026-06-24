"""
CPU-only Dual Compression Divergence (DCD) — no GPU, no training required.

Replaces neural PhysicsCompressor + GeneratorCompressor with classical
signal processing that encodes the same theoretical distinction:

  physics_regularity  — how well the image follows natural physical statistics
  generator_regularity — how well the image fits generator output patterns

DCD score = (1 - physics_regularity) - (1 - generator_regularity)
           = generator_regularity - physics_regularity

score_real = -DCD_score   (high = more likely real; matches compute_metrics convention)
p_fake     = sigmoid(DCD_score × 5)

Key features
------------
Physics (real images have these):
  psd_power_law_ratio — PSD(r=1)/PSD(r=2). Power law 1/f^4 → ratio ≈ 16.
                        Gaussian-smoothed generators → ratio ≈ 1.3.
  noise_signal_corr   — Pearson r(local noise std, local signal mean).
                        Camera (Poisson-like): r ≈ 0.3–0.6.
                        Generator (uniform noise): r ≈ 0.

Generator (fake images have these):
  noise_uniformity    — 1 − CoV(local noise variance). Constant generator
                        noise → CoV ≈ 0 → score ≈ 1. Signal-dependent
                        camera noise → CoV > 0.5 → score ≈ 0.
  mid_freq_ratio      — ΣP(r=2..5) / P(r=1). Gaussian rolloff pushes
                        relative energy toward r=2–5 vs pure DC dominance.
                        Real (power law): ≈ 0.08. Fake (Gaussian): > 1.0.
"""

import numpy as np
from scipy.ndimage import gaussian_filter


# ---------------------------------------------------------------------------
# CPUDCDDetector
# ---------------------------------------------------------------------------

class CPUDCDDetector:

    def _radial_psd(self, img: np.ndarray):
        """
        Vectorised radial-averaged power spectral density.

        Parameters
        ----------
        img : 2-D float array (H, W), any range

        Returns
        -------
        psd    : 1-D array, psd[r] = mean power at radial frequency r (pixels)
        radii  : 1-D int array 0 .. max_r
        """
        H, W = img.shape
        img_centered = img.astype(np.float64) - img.mean()

        fft2 = np.fft.fft2(img_centered)
        psd_2d = np.abs(fft2) ** 2
        psd_2d = np.fft.fftshift(psd_2d)

        cy, cx = H // 2, W // 2
        y_idx, x_idx = np.ogrid[-cy:H - cy, -cx:W - cx]
        r = np.sqrt(x_idx ** 2 + y_idx ** 2).astype(int)

        max_r = min(cy, cx) - 1
        r_clipped = r.clip(0, max_r)

        radial_sum = np.bincount(r_clipped.ravel(),
                                 weights=psd_2d.ravel(),
                                 minlength=max_r + 1)
        radial_cnt = np.bincount(r_clipped.ravel(),
                                 minlength=max_r + 1)

        with np.errstate(invalid="ignore", divide="ignore"):
            psd = np.where(radial_cnt > 0,
                           radial_sum / np.maximum(radial_cnt, 1),
                           0.0)

        return psd, np.arange(max_r + 1)

    # ------------------------------------------------------------------ #
    # Physics features                                                     #
    # ------------------------------------------------------------------ #

    def _psd_power_law_ratio(self, psd: np.ndarray) -> float:
        """
        PSD(r=1) / PSD(r=2).

        Real (1/f^4 power law): ratio ≈ 16  → normalised ≈ 1.0
        Fake (Gaussian rolloff): ratio ≈ 1.3 → normalised ≈ 0.02
        """
        if len(psd) < 3 or psd[1] < 1e-15 or psd[2] < 1e-15:
            return 0.5
        ratio = float(psd[1] / psd[2])
        # linear mapping: ratio=1 → 0.0,  ratio=16 → 1.0
        return float(np.clip((ratio - 1.0) / 15.0, 0.0, 1.0))

    def _noise_signal_correlation(self, img: np.ndarray) -> float:
        """
        Pearson r between local noise std and local signal mean.

        Poisson camera noise: noise_var ∝ signal_mean → r ≈ 0.3–0.6 → high
        Generator uniform noise: no dependency → r ≈ 0 → low
        """
        img_f = img.astype(np.float64)
        signal = gaussian_filter(img_f, sigma=3.0)
        noise = img_f - signal

        block = 16
        H, W = img_f.shape
        sig_means, noise_stds = [], []

        for i in range(0, H - block + 1, block):
            for j in range(0, W - block + 1, block):
                sig_means.append(float(signal[i:i + block, j:j + block].mean()))
                noise_stds.append(float(noise[i:i + block, j:j + block].std()))

        if len(sig_means) < 6:
            return 0.0

        sm = np.array(sig_means, dtype=np.float64)
        ns = np.array(noise_stds, dtype=np.float64)

        if sm.std() < 1e-9 or ns.std() < 1e-9:
            return 0.0

        corr = float(np.corrcoef(sm, ns)[0, 1])
        return float(np.clip(corr, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Generator features                                                   #
    # ------------------------------------------------------------------ #

    def _noise_uniformity(self, img: np.ndarray) -> float:
        """
        1 − CoV(local noise variance).

        Generator (constant noise sigma): CoV ≈ 0  → score ≈ 1.0  (fake)
        Camera (Poisson, signal-dependent): CoV > 0.5 → score ≈ 0  (real)
        """
        img_f = img.astype(np.float64)
        noise = img_f - gaussian_filter(img_f, sigma=3.0)

        block = 16
        H, W = img_f.shape
        noise_vars = []

        for i in range(0, H - block + 1, block):
            for j in range(0, W - block + 1, block):
                noise_vars.append(float(noise[i:i + block, j:j + block].var()))

        if len(noise_vars) < 6:
            return 0.5

        nv = np.array(noise_vars, dtype=np.float64)
        mean_nv = nv.mean()
        if mean_nv < 1e-12:
            return 0.5

        cov = nv.std() / mean_nv
        return float(np.clip(1.0 - cov, 0.0, 1.0))

    def _mid_freq_ratio(self, psd: np.ndarray) -> float:
        """
        Σ PSD(r=2..5) / PSD(r=1).

        Real (1/f^4): DC dominates hard, ratio ≈ 0.08  → low (not fake)
        Fake (Gaussian sigma=8): peak near r=2, ratio > 1.0 → clipped to 1.0
        """
        if len(psd) < 6 or psd[1] < 1e-15:
            return 0.5
        mid_sum = float(np.sum(psd[2:6]))   # r = 2, 3, 4, 5
        ratio = mid_sum / (float(psd[1]) + 1e-15)
        return float(np.clip(ratio, 0.0, 1.0))

    # ------------------------------------------------------------------ #
    # Main entry point                                                     #
    # ------------------------------------------------------------------ #

    def detect(self, img_2d: np.ndarray) -> dict:
        """
        Classify a single image.

        Parameters
        ----------
        img_2d : H × W float array in [0, 1]

        Returns
        -------
        dict with keys:
          score_real          — higher = more likely REAL  (matches compute_metrics)
          p_fake              — probability of being fake (sigmoid of DCD score)
          dcd_score           — raw DCD: positive = fake, negative = real
          physics_regularity  — [0,1] how well image follows physical statistics
          generator_regularity— [0,1] how well image fits generator patterns
          psd_ratio_feature   — component score
          noise_signal_corr   — component score
          noise_uniformity    — component score
          mid_freq_ratio      — component score
        """
        psd, _ = self._radial_psd(img_2d)

        # Physics features (high = real)
        phys1 = self._psd_power_law_ratio(psd)
        phys2 = self._noise_signal_correlation(img_2d)
        physics_regularity = 0.5 * (phys1 + phys2)

        # Generator features (high = fake)
        gen1 = self._noise_uniformity(img_2d)
        gen2 = self._mid_freq_ratio(psd)
        generator_regularity = 0.5 * (gen1 + gen2)

        # DCD score: positive = fake
        physics_loss = 1.0 - physics_regularity
        generator_loss = 1.0 - generator_regularity
        dcd_score = float(physics_loss - generator_loss)

        # score_real for compute_metrics (higher = real)
        score_real = -dcd_score

        p_fake = 1.0 / (1.0 + np.exp(-dcd_score * 5.0))

        return {
            "score_real": float(score_real),
            "p_fake": float(p_fake),
            "dcd_score": float(dcd_score),
            "physics_regularity": float(physics_regularity),
            "generator_regularity": float(generator_regularity),
            "psd_ratio_feature": float(phys1),
            "noise_signal_corr": float(phys2),
            "noise_uniformity": float(gen1),
            "mid_freq_ratio": float(gen2),
        }


# ---------------------------------------------------------------------------
# Single-feature ablation baselines (for ablation study)
# ---------------------------------------------------------------------------

class PSDRatioBaseline:
    """Physics-only: PSD power law ratio."""

    def __init__(self):
        self._core = CPUDCDDetector()

    def score(self, img_2d: np.ndarray) -> float:
        """Returns score_real (high = real)."""
        psd, _ = self._core._radial_psd(img_2d)
        return self._core._psd_power_law_ratio(psd)


class NoiseCorrelationBaseline:
    """Physics-only: noise-signal correlation."""

    def __init__(self):
        self._core = CPUDCDDetector()

    def score(self, img_2d: np.ndarray) -> float:
        return self._core._noise_signal_correlation(img_2d)


class NoiseUniformityBaseline:
    """Generator-only: noise uniformity (returns p_fake, not score_real)."""

    def __init__(self):
        self._core = CPUDCDDetector()

    def score_real(self, img_2d: np.ndarray) -> float:
        """Returns score_real = 1 - noise_uniformity."""
        return 1.0 - self._core._noise_uniformity(img_2d)


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from data_gen import generate_dataset

    print("CPU DCD smoke test — generating 10 real + 10 fake ...")
    data = generate_dataset(n_real=10, n_fake=10, img_size=64, seed=42)
    images = data["images"].numpy()   # (20, 1, 64, 64)
    labels = data["labels"].numpy()   # 1=real, 0=fake

    detector = CPUDCDDetector()
    scores = []
    for i in range(len(images)):
        img = images[i, 0]   # (64, 64)
        out = detector.detect(img)
        scores.append(out["score_real"])
        print(
            f"  img {i:2d}  label={labels[i]}  "
            f"score_real={out['score_real']:+.3f}  "
            f"psd_ratio={out['psd_ratio_feature']:.3f}  "
            f"noise_corr={out['noise_signal_corr']:.3f}  "
            f"mid_freq={out['mid_freq_ratio']:.3f}"
        )

    from utils import compute_auc
    auc = compute_auc(np.array(scores), labels)
    print(f"\nSmoke-test AUC (n=20, 64×64): {auc:.4f}")
