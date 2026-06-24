"""
Challenger-1: Percentile-Rank Normalization (PRN)
Replaces the min-max normalization in Phase 3 (Section 4.1) of the ADD.

Weak point addressed:
    Min-max normalization over a calibration set is brittle under heavy-tailed
    loss distributions. A single outlier can stretch the scale such that 90% of
    real inference scores collapse into a narrow band, reducing the DCD score's
    discriminative range. It is also non-robust: any inference-time value outside
    [cal_min, cal_max] clips to 0 or 1, destroying the score's informativeness.

Challenger-1 fix:
    Build an empirical CDF (quantile function) from the calibration losses and
    map each raw loss through that CDF. This is the QuantileTransformer approach:
    - Monotone (preserves ordering — the detection guarantee is unchanged)
    - Outlier-robust (extreme values map to quantile ~0 or ~1, not invalid ranges)
    - Distributional: both norm_physics and norm_generator become U[0,1], giving
      the DCD score maximum dynamic range regardless of the raw loss scale.

Interface is a drop-in replacement for the two normalize() calls in Phase 3.
"""

import numpy as np
from typing import Optional


class PercentileRankNormalizer:
    """
    Empirical CDF normalizer.  Fit once on calibration losses; call transform()
    at inference.  Replaces the linear (min-max) normalize() in Section 4.1.

    Parameters
    ----------
    n_quantiles : int
        Resolution of the stored CDF.  1000 is sufficient for 20K-sample
        calibration sets; use 500 for memory-constrained edge deployments.
    clip_percentile : float
        Clamp the calibration distribution at [clip_percentile, 100-clip_percentile]
        before building the CDF.  Default 0.5 drops the bottom/top 0.5% to
        prevent a handful of extreme calibration values from distorting the scale.
    """

    def __init__(self, n_quantiles: int = 1000, clip_percentile: float = 0.5):
        if not (0.0 <= clip_percentile < 50.0):
            raise ValueError("clip_percentile must be in [0, 50)")
        self.n_quantiles = n_quantiles
        self.clip_percentile = clip_percentile

        # Set after fit()
        self._quantile_values: Optional[np.ndarray] = None   # shape (n_quantiles,)
        self._fitted = False

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------

    def fit(self, calibration_losses: np.ndarray) -> "PercentileRankNormalizer":
        """
        Build the empirical CDF from a 1-D array of raw losses observed on the
        calibration set (either all physics_loss values or all generator_loss
        values — one normalizer per compressor branch).

        Parameters
        ----------
        calibration_losses : np.ndarray, shape (N,)
            Raw scalar loss values from one compressor branch over the calibration
            set.  Typically N = 20 000 (10K real + 10K synthetic).
        """
        losses = np.asarray(calibration_losses, dtype=np.float64).ravel()
        if losses.size < 2:
            raise ValueError("Need at least 2 calibration samples.")

        # Clip extreme percentiles before computing quantile grid
        lo = np.percentile(losses, self.clip_percentile)
        hi = np.percentile(losses, 100.0 - self.clip_percentile)
        losses_clipped = np.clip(losses, lo, hi)

        # Store the quantile grid: n_quantiles evenly spaced percentile values
        percentiles = np.linspace(0.0, 100.0, self.n_quantiles)
        self._quantile_values = np.percentile(losses_clipped, percentiles)
        self._fitted = True
        return self

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def transform(self, loss: float) -> float:
        """
        Map a single raw loss value to [0, 1] via the fitted empirical CDF.

        Uses binary search (O(log n_quantiles)) — negligible latency (<0.1ms).

        Parameters
        ----------
        loss : float
            Raw loss from either the Physics Compressor or Generator Compressor.

        Returns
        -------
        float in [0, 1]
            Normalized loss.  Values below the calibration minimum map to ~0;
            values above the calibration maximum map to ~1.
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform().")
        q = self._quantile_values
        # np.searchsorted returns index in [0, n_quantiles]
        idx = np.searchsorted(q, loss, side="right")
        # Convert index to fractional quantile in [0, 1]
        normalized = float(idx) / float(self.n_quantiles)
        return float(np.clip(normalized, 0.0, 1.0))

    def transform_batch(self, losses: np.ndarray) -> np.ndarray:
        """
        Vectorized batch transform.  Used during calibration and evaluation.

        Parameters
        ----------
        losses : np.ndarray, shape (N,)

        Returns
        -------
        np.ndarray, shape (N,), dtype float64, values in [0, 1]
        """
        if not self._fitted:
            raise RuntimeError("Call fit() before transform_batch().")
        q = self._quantile_values
        indices = np.searchsorted(q, losses, side="right")
        normalized = indices.astype(np.float64) / float(self.n_quantiles)
        return np.clip(normalized, 0.0, 1.0)

    # ------------------------------------------------------------------
    # Serialization helpers (lightweight — avoids sklearn dependency)
    # ------------------------------------------------------------------

    def state_dict(self) -> dict:
        """Return a JSON-serializable dict for checkpoint saving."""
        if not self._fitted:
            raise RuntimeError("Normalizer not fitted — nothing to save.")
        return {
            "n_quantiles": self.n_quantiles,
            "clip_percentile": self.clip_percentile,
            "quantile_values": self._quantile_values.tolist(),
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "PercentileRankNormalizer":
        """Restore a fitted normalizer from a checkpoint dict."""
        obj = cls(n_quantiles=d["n_quantiles"], clip_percentile=d["clip_percentile"])
        obj._quantile_values = np.array(d["quantile_values"], dtype=np.float64)
        obj._fitted = True
        return obj


# ---------------------------------------------------------------------------
# Drop-in replacement for Phase 3 normalization block
# ---------------------------------------------------------------------------

class DCDNormalizerPRN:
    """
    Paired normalizer: one PercentileRankNormalizer per compressor branch.
    Replaces the two inline normalize() calls in algorithm_design.md Section 4.1.

    Usage (mirrors the ADD pseudocode exactly):

        # --- at calibration time (once) ---
        normalizer = DCDNormalizerPRN()
        normalizer.fit(physics_losses_cal, generator_losses_cal)

        # --- at inference ---
        norm_physics   = normalizer.physics(physics_loss)
        norm_generator = normalizer.generator(generator_loss)
        DCD_score      = norm_physics - norm_generator
    """

    def __init__(self, n_quantiles: int = 1000, clip_percentile: float = 0.5):
        self._pc_norm = PercentileRankNormalizer(n_quantiles, clip_percentile)
        self._gc_norm = PercentileRankNormalizer(n_quantiles, clip_percentile)

    def fit(
        self,
        physics_losses_cal: np.ndarray,
        generator_losses_cal: np.ndarray,
    ) -> "DCDNormalizerPRN":
        """
        Fit both normalizers from calibration-set losses.

        Parameters
        ----------
        physics_losses_cal : np.ndarray, shape (N,)
            physics_loss values for N calibration images (real + synthetic mixed).
        generator_losses_cal : np.ndarray, shape (N,)
            generator_loss values for the same N calibration images.
        """
        self._pc_norm.fit(physics_losses_cal)
        self._gc_norm.fit(generator_losses_cal)
        return self

    def physics(self, physics_loss: float) -> float:
        """Normalize a single physics_loss value."""
        return self._pc_norm.transform(physics_loss)

    def generator(self, generator_loss: float) -> float:
        """Normalize a single generator_loss value."""
        return self._gc_norm.transform(generator_loss)

    def dcd_score(self, physics_loss: float, generator_loss: float) -> float:
        """
        Compute the full DCD score in one call.
        DCD_score = norm_physics - norm_generator  ∈ [-1, 1]
        """
        return self.physics(physics_loss) - self.generator(generator_loss)

    def state_dict(self) -> dict:
        return {
            "pc_norm": self._pc_norm.state_dict(),
            "gc_norm": self._gc_norm.state_dict(),
        }

    @classmethod
    def from_state_dict(cls, d: dict) -> "DCDNormalizerPRN":
        obj = cls.__new__(cls)
        obj._pc_norm = PercentileRankNormalizer.from_state_dict(d["pc_norm"])
        obj._gc_norm = PercentileRankNormalizer.from_state_dict(d["gc_norm"])
        return obj


# ---------------------------------------------------------------------------
# Comparison utility: run both normalizers side-by-side to quantify the delta
# ---------------------------------------------------------------------------

def compare_normalization_methods(
    physics_losses_cal: np.ndarray,
    generator_losses_cal: np.ndarray,
    physics_losses_test: np.ndarray,
    generator_losses_test: np.ndarray,
    labels_test: np.ndarray,
) -> dict:
    """
    Compare min-max (ADD baseline) vs. PRN (Challenger-1) on a test set.

    Returns a dict with AUC and dynamic-range statistics for both methods.
    Requires scikit-learn only for AUC computation (already in ADD dependencies).
    """
    from sklearn.metrics import roc_auc_score

    # --- Baseline: min-max (ADD Section 4.1) ---
    def minmax_norm(val, lo, hi):
        return (val - lo) / (hi - lo + 1e-8)

    pc_min, pc_max = physics_losses_cal.min(), physics_losses_cal.max()
    gc_min, gc_max = generator_losses_cal.min(), generator_losses_cal.max()

    mm_physics = np.array([minmax_norm(v, pc_min, pc_max) for v in physics_losses_test])
    mm_generator = np.array([minmax_norm(v, gc_min, gc_max) for v in generator_losses_test])
    mm_dcd = mm_physics - mm_generator

    # --- Challenger-1: PRN ---
    prn = DCDNormalizerPRN()
    prn.fit(physics_losses_cal, generator_losses_cal)

    prn_physics = prn._pc_norm.transform_batch(physics_losses_test)
    prn_generator = prn._gc_norm.transform_batch(generator_losses_test)
    prn_dcd = prn_physics - prn_generator

    # AUC (higher DCD = FAKE = label 1)
    auc_mm = roc_auc_score(labels_test, mm_dcd)
    auc_prn = roc_auc_score(labels_test, prn_dcd)

    # Dynamic range: interquartile range of DCD scores (wider = more discriminative)
    def iqr(arr):
        return float(np.percentile(arr, 75) - np.percentile(arr, 25))

    return {
        "auc_minmax": round(auc_mm, 4),
        "auc_prn": round(auc_prn, 4),
        "auc_delta": round(auc_prn - auc_mm, 4),
        "dcd_iqr_minmax": round(iqr(mm_dcd), 4),
        "dcd_iqr_prn": round(iqr(prn_dcd), 4),
        "iqr_delta": round(iqr(prn_dcd) - iqr(mm_dcd), 4),
    }


# ---------------------------------------------------------------------------
# Quick smoke test (no external data required)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)

    # Simulate heavy-tailed calibration losses (log-normal approximates real distributions)
    # Real images: physics_loss LOW, generator_loss HIGH
    # Fake images: physics_loss HIGH, generator_loss LOW
    n_cal = 20_000
    n_test = 4_000

    # Physics losses: real=low(~0.04), fake=high(~0.12) + heavy tail
    pc_real_cal = rng.lognormal(mean=-3.5, sigma=0.6, size=n_cal // 2)   # ~0.03-0.06
    pc_fake_cal = rng.lognormal(mean=-2.1, sigma=0.7, size=n_cal // 2)   # ~0.08-0.18
    pc_cal = np.concatenate([pc_real_cal, pc_fake_cal])

    # Generator losses: real=high(~0.08), fake=low(~0.02)
    gc_real_cal = rng.lognormal(mean=-2.5, sigma=0.6, size=n_cal // 2)   # ~0.06-0.12
    gc_fake_cal = rng.lognormal(mean=-4.0, sigma=0.5, size=n_cal // 2)   # ~0.01-0.03
    gc_cal = np.concatenate([gc_real_cal, gc_fake_cal])

    # Test set
    pc_real_test = rng.lognormal(mean=-3.5, sigma=0.6, size=n_test // 2)
    pc_fake_test = rng.lognormal(mean=-2.1, sigma=0.7, size=n_test // 2)
    gc_real_test = rng.lognormal(mean=-2.5, sigma=0.6, size=n_test // 2)
    gc_fake_test = rng.lognormal(mean=-4.0, sigma=0.5, size=n_test // 2)

    pc_test = np.concatenate([pc_real_test, pc_fake_test])
    gc_test = np.concatenate([gc_real_test, gc_fake_test])
    labels = np.array([0] * (n_test // 2) + [1] * (n_test // 2))  # 0=real, 1=fake

    results = compare_normalization_methods(pc_cal, gc_cal, pc_test, gc_test, labels)
    print("Normalization comparison (simulated heavy-tailed losses):")
    for k, v in results.items():
        print(f"  {k}: {v}")
