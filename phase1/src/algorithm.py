"""
Dual Compression Divergence (DCD) — Phase 1 Implementation
Algorithm Design Document v1.0 | 2026-06-24

DCD_score = normalize(physics_loss) - normalize(generator_loss)
Positive → FAKE. Negative → REAL.
"""

from __future__ import annotations

import time
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _try_vgg16() -> Optional[nn.Module]:
    """Return VGG-16 feature extractor or None if torchvision unavailable."""
    try:
        vgg = tvm.vgg16(weights=tvm.VGG16_Weights.IMAGENET1K_V1)
        vgg.eval()
        return vgg.features
    except Exception:
        return None


class PerceptualLoss(nn.Module):
    """VGG-16 perceptual loss on relu2_2 and relu4_2 features.
    Falls back to zero if VGG cannot be loaded (no internet / no weights).
    """

    # Layer indices in vgg.features that correspond to relu2_2 and relu4_2
    _RELU2_2 = 9
    _RELU4_2 = 23

    def __init__(self) -> None:
        super().__init__()
        vgg = _try_vgg16()
        if vgg is not None:
            self.slice1 = nn.Sequential(*list(vgg.children())[: self._RELU2_2 + 1])
            self.slice2 = nn.Sequential(*list(vgg.children())[self._RELU2_2 + 1 : self._RELU4_2 + 1])
            for p in self.parameters():
                p.requires_grad_(False)
            self._available = True
        else:
            self._available = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self._available:
            return pred.new_zeros(1).squeeze()
        h1_p = self.slice1(pred)
        h1_t = self.slice1(target)
        h2_p = self.slice2(h1_p)
        h2_t = self.slice2(h1_t)
        return F.mse_loss(h1_p, h1_t) + F.mse_loss(h2_p, h2_t)


# ---------------------------------------------------------------------------
# Physics Compressor sub-modules
# ---------------------------------------------------------------------------

class _ResBlock(nn.Module):
    """Conv → BN → ReLU → Conv → BN → (skip) → ReLU.
    Optional 2× bilinear upsample before first conv (ADD §2.3).
    Optional strided downsample via stride=2 on first conv.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        upsample: bool = False,
    ) -> None:
        super().__init__()
        self.upsample = upsample
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)

        self.skip: Optional[nn.Module] = None
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.upsample:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        identity = x if self.skip is None else self.skip(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + identity, inplace=True)


class PhysicsReconstructor(nn.Module):
    """Lightweight CNN decoder: 7-channel physics features → 3-channel RGB.
    Architecture from ADD §2.3.
    """

    def __init__(self) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(7, 64, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        self.res1 = _ResBlock(64, 64)
        self.res2 = _ResBlock(64, 128, stride=2)   # 256×256
        self.res3 = _ResBlock(128, 128)
        self.res4 = _ResBlock(128, 64, upsample=True)  # 512×512
        self.head = nn.Sequential(
            nn.Conv2d(64, 3, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, physics_features: torch.Tensor) -> torch.Tensor:
        x = self.stem(physics_features)
        x = self.res1(x)
        x = self.res2(x)
        x = self.res3(x)
        x = self.res4(x)
        return self.head(x)


class PhysicsCompressor(nn.Module):
    """Physics Compressor (PC) — ADD §2.

    Pretrained depth / normal / illumination estimators are STUBBED with random
    tensors (matching the correct output shape) so the code runs without model
    weights. Swap each stub for the real pretrained model before training.

    Returns physics_loss = L1 + 0.1 * perceptual.
    """

    def __init__(self, image_size: int = 512) -> None:
        super().__init__()
        self.image_size = image_size
        self.reconstructor = PhysicsReconstructor()
        self.perceptual = PerceptualLoss()

        # Calibration constants (set after calibration run; defaults are neutral)
        self.register_buffer("cal_min", torch.tensor(0.0))
        self.register_buffer("cal_max", torch.tensor(0.3))

    # ------------------------------------------------------------------
    # Stubbed pretrained estimators — replace bodies with real inference
    # ------------------------------------------------------------------

    def _depth_stub(self, x: torch.Tensor) -> torch.Tensor:
        """MiDaS DPT-Large: returns (B, 1, H, W) depth map."""
        B, _, H, W = x.shape
        return torch.rand(B, 1, H, W, device=x.device)

    def _normals_stub(self, x: torch.Tensor) -> torch.Tensor:
        """Omnidata v2: returns (B, 3, H, W) normal map in [-1, 1]."""
        B, _, H, W = x.shape
        return torch.rand(B, 3, H, W, device=x.device) * 2 - 1

    def _illumination_stub(self, x: torch.Tensor) -> torch.Tensor:
        """DPT-Illumination: returns (B, 3, H, W) lighting map."""
        B, _, H, W = x.shape
        return torch.rand(B, 3, H, W, device=x.device)

    # ------------------------------------------------------------------

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) in [-1, 1], ideally 512×512.
        Returns dict with keys: physics_loss, physics_loss_norm, recon.
        """
        image_512 = F.interpolate(
            image, size=(self.image_size, self.image_size),
            mode="bilinear", align_corners=False,
        )

        with torch.no_grad():
            depth = self._depth_stub(image_512)       # (B,1,H,W)
            normals = self._normals_stub(image_512)   # (B,3,H,W)
            lighting = self._illumination_stub(image_512)  # (B,3,H,W)

        physics_features = torch.cat([depth, normals, lighting], dim=1)  # 7ch
        recon = self.reconstructor(physics_features)

        l1 = F.l1_loss(recon, image_512)
        perc = self.perceptual(recon, image_512)
        physics_loss = l1 + 0.1 * perc

        # Normalize to [0, 1] using calibration constants
        physics_loss_norm = (physics_loss - self.cal_min) / (
            self.cal_max - self.cal_min + 1e-8
        )
        physics_loss_norm = physics_loss_norm.clamp(0.0, 1.0)

        return {
            "physics_loss": physics_loss,
            "physics_loss_norm": physics_loss_norm,
            "recon": recon,
        }


# ---------------------------------------------------------------------------
# Generator Compressor — VAE
# ---------------------------------------------------------------------------

class _VAEEncoder(nn.Module):
    """Convolutional VAE encoder: 3×256×256 → (mu, log_var) each 512-dim.
    Architecture from ADD §3.2.
    """

    def __init__(self, latent_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, stride=2, padding=1),    # 128×128
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 4, stride=2, padding=1),  # 64×64
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 256, 4, stride=2, padding=1), # 32×32
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 512, 4, stride=2, padding=1), # 16×16
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(512),
            nn.Flatten(),
            nn.Linear(512 * 16 * 16, 1024),
        )
        self.mu_head = nn.Linear(1024, latent_dim)
        self.logvar_head = nn.Linear(1024, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.mu_head(h), self.logvar_head(h)


class _VAEDecoder(nn.Module):
    """Convolutional VAE decoder: 512-dim latent → 3×256×256.
    Architecture from ADD §3.2.
    """

    def __init__(self, latent_dim: int = 512) -> None:
        super().__init__()
        self.linear = nn.Linear(latent_dim, 512 * 16 * 16)
        self.net = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 4, stride=2, padding=1),  # 32×32
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(256),
            nn.ConvTranspose2d(256, 128, 4, stride=2, padding=1),  # 64×64
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(128),
            nn.ConvTranspose2d(128, 64, 4, stride=2, padding=1),   # 128×128
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.ConvTranspose2d(64, 3, 4, stride=2, padding=1),     # 256×256
            nn.Tanh(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        h = self.linear(z).view(-1, 512, 16, 16)
        return self.net(h)


class GeneratorCompressor(nn.Module):
    """Generator Compressor (GC) — ADD §3.

    Lightweight convolutional VAE (~28M params) trained exclusively on
    synthetic images. At inference, only recon_loss (MSE) is used for the
    detection score (ADD §3.4).
    """

    def __init__(self, latent_dim: int = 512, beta: float = 0.001) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.beta = beta
        self.encoder = _VAEEncoder(latent_dim)
        self.decoder = _VAEDecoder(latent_dim)

        # Calibration constants
        self.register_buffer("cal_min", torch.tensor(0.0))
        self.register_buffer("cal_max", torch.tensor(0.15))

    @staticmethod
    def reparameterize(mu: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(
        self,
        image: torch.Tensor,
        training: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) in [-1, 1].
            training: if True also returns kl_loss for training ELBO.
        Returns dict with keys: generator_loss, generator_loss_norm,
                                 recon, [kl_loss if training].
        """
        image_256 = F.interpolate(
            image, size=(256, 256), mode="bilinear", align_corners=False
        )
        mu, log_var = self.encoder(image_256)

        if training or self.training:
            z = self.reparameterize(mu, log_var)
        else:
            z = mu  # deterministic at eval inference

        recon = self.decoder(z)
        recon_loss = F.mse_loss(recon, image_256)

        # ADD §3.4: at inference only recon_loss is the score
        generator_loss = recon_loss

        generator_loss_norm = (generator_loss - self.cal_min) / (
            self.cal_max - self.cal_min + 1e-8
        )
        generator_loss_norm = generator_loss_norm.clamp(0.0, 1.0)

        out: Dict[str, torch.Tensor] = {
            "generator_loss": generator_loss,
            "generator_loss_norm": generator_loss_norm,
            "recon": recon,
        }

        if training or self.training:
            kl_loss = -0.5 * torch.mean(
                1 + log_var - mu.pow(2) - log_var.exp()
            )
            out["elbo_loss"] = recon_loss + self.beta * kl_loss
            out["kl_loss"] = kl_loss

        return out


# ---------------------------------------------------------------------------
# DCDDetector
# ---------------------------------------------------------------------------

class DCDDetector(nn.Module):
    """Combines PhysicsCompressor and GeneratorCompressor into a single
    DCD score.  ADD §4.

    dcd_score = norm_physics - norm_generator
    Positive → FAKE. Negative → REAL. Threshold default = 0.0.
    """

    def __init__(
        self,
        threshold: float = 0.0,
        cal_physics_min: float = 0.0,
        cal_physics_max: float = 0.3,
        cal_gen_min: float = 0.0,
        cal_gen_max: float = 0.15,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.physics = PhysicsCompressor()
        self.generator = GeneratorCompressor()

        # Apply calibration constants from constructor args
        self.physics.cal_min.fill_(cal_physics_min)
        self.physics.cal_max.fill_(cal_physics_max)
        self.generator.cal_min.fill_(cal_gen_min)
        self.generator.cal_max.fill_(cal_gen_max)

        # Bootstrap CI models placeholder (list of (w, b) pairs)
        # In production these are fitted IsotonicRegression instances.
        # Here we store a simple linear surrogate for the smoke test.
        self._n_bootstrap = 200
        self._bootstrap_ready = False

    @torch.no_grad()
    def _compute_ci(self, dcd_score: float) -> Tuple[float, float]:
        """Approximate CI via ±0.05 linear surrogate (pre-calibration stub)."""
        p = torch.sigmoid(torch.tensor(dcd_score * 5.0)).item()
        return max(0.0, p - 0.05), min(1.0, p + 0.05)

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) tensor in [-1, 1].
        Returns:
            dcd_score       — scalar (mean over batch)
            physics_loss    — raw float
            generator_loss  — raw float
            p_fake          — calibrated P(fake) in (0,1)
            ci_lower        — lower 90% CI bound
            ci_upper        — upper 90% CI bound
            verdict         — 1.0 = FAKE, 0.0 = REAL
        """
        pc_out = self.physics(image)
        gc_out = self.generator(image, training=False)

        norm_p = pc_out["physics_loss_norm"]
        norm_g = gc_out["generator_loss_norm"]
        dcd_score = (norm_p - norm_g).mean()

        p_fake = torch.sigmoid(dcd_score * 5.0)  # soft probability
        ci_lower, ci_upper = self._compute_ci(dcd_score.item())
        verdict = (dcd_score > self.threshold).float()

        return {
            "dcd_score": dcd_score,
            "physics_loss": pc_out["physics_loss"],
            "generator_loss": gc_out["generator_loss"],
            "physics_loss_norm": norm_p,
            "generator_loss_norm": norm_g,
            "p_fake": p_fake,
            "ci_lower": torch.tensor(ci_lower),
            "ci_upper": torch.tensor(ci_upper),
            "verdict": verdict,
        }


# ---------------------------------------------------------------------------
# MultiScaleDCD  —  ADD §5
# ---------------------------------------------------------------------------

class MultiScaleDCD(nn.Module):
    """Applies DCDDetector at 3 scales (512, 256, 128→256) and 8 random crops,
    then aggregates 11 scores with learned linear weights (ADD §5.4).

    If face detection is not available, 8 random 256×256 crops are used for
    all images (ADD §5.3 fallback).
    """

    N_SCORES = 11  # 3 scales + 8 crops

    def __init__(self, threshold: float = 0.0) -> None:
        super().__init__()
        self.detector = DCDDetector(threshold=threshold)

        # Learnable aggregation weights (11 scores + bias → sigmoid → P(fake))
        self.agg_weights = nn.Parameter(torch.ones(self.N_SCORES) / self.N_SCORES)
        self.agg_bias = nn.Parameter(torch.zeros(1))

    def _random_crops(
        self,
        image: torch.Tensor,
        n: int = 8,
        crop_size: int = 256,
    ) -> List[torch.Tensor]:
        """Extract n random crops of crop_size × crop_size from the image."""
        B, C, H, W = image.shape
        crops = []
        for _ in range(n):
            max_y = max(H - crop_size, 0)
            max_x = max(W - crop_size, 0)
            top = torch.randint(0, max_y + 1, (1,)).item() if max_y > 0 else 0
            left = torch.randint(0, max_x + 1, (1,)).item() if max_x > 0 else 0
            crop = image[
                :, :,
                top : top + min(crop_size, H),
                left : left + min(crop_size, W),
            ]
            crop = F.interpolate(
                crop, size=(crop_size, crop_size),
                mode="bilinear", align_corners=False,
            )
            crops.append(crop)
        return crops

    def _scale_score(self, image: torch.Tensor, size: int) -> torch.Tensor:
        """Run detector at a given spatial resolution; return dcd_score."""
        img_resized = F.interpolate(
            image, size=(size, size), mode="bilinear", align_corners=False
        )
        out = self.detector(img_resized)
        return out["dcd_score"].detach()

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Args:
            image: (B, 3, H, W) in [-1, 1].
        Returns dict matching DCDDetector schema plus scale_scores list.
        """
        # --- Scale scores (ADD §5.2) ---
        s0 = self._scale_score(image, 512)   # full
        s1 = self._scale_score(image, 256)   # half
        # S2: quarter → upsample to 256 before GC handled inside detector
        s2 = self._scale_score(image, 128)

        scale_scores = [s0, s1, s2]

        # --- Crop scores (ADD §5.3 random-crop fallback) ---
        crops = self._random_crops(image, n=8, crop_size=256)
        crop_scores = []
        for crop in crops:
            out = self.detector(crop)
            crop_scores.append(out["dcd_score"].detach())

        # Collect all 11 scores
        all_scores = torch.stack(scale_scores + crop_scores, dim=0)  # (11,)

        # Aggregation: sigmoid(w · scores + b) → P(fake) (ADD §5.4)
        w = torch.softmax(self.agg_weights, dim=0)  # positive, sum=1
        final_score = (w * all_scores).sum() + self.agg_bias.squeeze()
        p_fake = torch.sigmoid(final_score)

        # Also run a single full-resolution forward for raw losses
        base_out = self.detector(image)

        ci_lower, ci_upper = self.detector._compute_ci(final_score.item())

        return {
            "dcd_score": final_score,
            "physics_loss": base_out["physics_loss"],
            "generator_loss": base_out["generator_loss"],
            "p_fake": p_fake,
            "ci_lower": torch.tensor(ci_lower),
            "ci_upper": torch.tensor(ci_upper),
            "verdict": (p_fake > 0.5).float(),
            "scale_scores": scale_scores,
            "crop_scores": crop_scores,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    batch = torch.randn(2, 3, 224, 224, device=device) * 0.5

    # --- DCDDetector ---
    print("\n=== DCDDetector smoke test ===")
    detector = DCDDetector().to(device).eval()
    t0 = time.time()
    with torch.no_grad():
        out = detector(batch)
    ms = (time.time() - t0) * 1000
    for k, v in out.items():
        val = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
        print(f"  {k}: {val}")
    print(f"  inference_ms: {ms:.1f}")

    # --- MultiScaleDCD ---
    print("\n=== MultiScaleDCD smoke test ===")
    ms_dcd = MultiScaleDCD().to(device).eval()
    t0 = time.time()
    with torch.no_grad():
        ms_out = ms_dcd(batch)
    ms_time = (time.time() - t0) * 1000
    for k, v in ms_out.items():
        if isinstance(v, list):
            print(f"  {k}: [{', '.join(f'{x.item():.4f}' for x in v)}]")
        elif isinstance(v, torch.Tensor) and v.numel() == 1:
            print(f"  {k}: {v.item():.4f}")
        else:
            print(f"  {k}: {v}")
    print(f"  inference_ms: {ms_time:.1f}")

    print("\nSmoke test PASSED.")
