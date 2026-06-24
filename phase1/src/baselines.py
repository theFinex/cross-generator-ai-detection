"""
DCD Baseline Detectors — Phase 1

Three baselines for comparison against DCDDetector:

1. CLIPDetector     — CLIP image encoder + linear probe (stubbed)
2. DIRE_Lite        — Single VAE reconstruction error ("half DCD")
3. ArtifactCNN      — ResNet-50 binary classifier (real vs fake)

All implement the same forward() interface:
    Input : (B, 3, H, W) tensor in [-1, 1]
    Output: dict with keys → score (float), p_fake (float), verdict (0/1)
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tvm

from algorithm import GeneratorCompressor


# ---------------------------------------------------------------------------
# 1. CLIPDetector — CLIP linear probe (stubbed weights)
# ---------------------------------------------------------------------------

class CLIPDetector(nn.Module):
    """CLIP ViT-B/32 image encoder → linear probe → P(fake).

    The CLIP encoder is STUBBED with a random projection to avoid requiring
    the openai/clip package. Replace ``_clip_encode`` with the real CLIP
    forward once weights are available.

    Linear probe: single Linear(512, 1) trained on calibration set.
    Placeholder weights default to random init (AUC ≈ 0.5 until trained).
    """

    CLIP_DIM = 512  # ViT-B/32 embedding dimension

    def __init__(self, clip_dim: int = CLIP_DIM) -> None:
        super().__init__()
        self.clip_dim = clip_dim
        # Stub: 3×224×224 → 512-dim embedding via random projection
        self._stub_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((14, 14)),          # 3×14×14
            nn.Flatten(),                            # 588
            nn.Linear(3 * 14 * 14, clip_dim),       # 512
            nn.LayerNorm(clip_dim),
        )
        for p in self._stub_proj.parameters():
            p.requires_grad_(False)  # pretrained CLIP is frozen

        # Linear probe (the only trainable part)
        self.probe = nn.Linear(clip_dim, 1)

    def _clip_encode(self, image: torch.Tensor) -> torch.Tensor:
        """Stub: replace with real CLIP ViT-B/32 encode call.

        Real usage::

            import clip
            model, preprocess = clip.load("ViT-B/32", device=device)
            with torch.no_grad():
                feats = model.encode_image(preprocess(pil_img).unsqueeze(0))
        """
        img_224 = F.interpolate(
            image, size=(224, 224), mode="bilinear", align_corners=False
        )
        return self._stub_proj(img_224)

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        feats = self._clip_encode(image)          # (B, 512)
        logit = self.probe(feats).squeeze(-1)     # (B,)
        p_fake = torch.sigmoid(logit).mean()
        score = logit.mean()
        return {
            "score": score,
            "p_fake": p_fake,
            "verdict": (p_fake > 0.5).float(),
        }


# ---------------------------------------------------------------------------
# 2. DIRE_Lite — Single VAE reconstruction error ("half DCD")
# ---------------------------------------------------------------------------

class DIRE_Lite(nn.Module):
    """Diffusion Image Reconstruction Error — Lite variant.

    Uses the same VAE as DCD's GeneratorCompressor but WITHOUT the
    physics compressor. Detection signal = generator_loss only.

    In the DCD framing this is the "half DCD" — it captures the generator
    side of the dual-compressor race but lacks the physics reference signal.

    Score: high generator_loss → REAL (VAE struggles to reconstruct real imgs)
    Threshold: 0.5 on normalized loss (default, tunable).
    """

    def __init__(self, threshold: float = 0.5) -> None:
        super().__init__()
        self.threshold = threshold
        self.vae = GeneratorCompressor()

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        """High reconstruction error → image is REAL (VAE is trained on fakes).
        Invert for p_fake: p_fake = 1 - norm_gen_loss.
        """
        out = self.vae(image, training=False)
        norm_loss = out["generator_loss_norm"]  # low=fake, high=real

        # DIRE convention: higher reconstruction error for REAL images
        # p_fake = 1 - norm_loss (high norm_loss means more real-like)
        p_fake = (1.0 - norm_loss).mean()
        score = out["generator_loss"].mean()

        return {
            "score": score,
            "p_fake": p_fake,
            "verdict": (p_fake > self.threshold).float(),
            "generator_loss": score,
            "generator_loss_norm": norm_loss.mean(),
        }


# ---------------------------------------------------------------------------
# 3. ArtifactCNN — ResNet-50 binary classifier
# ---------------------------------------------------------------------------

class ArtifactCNN(nn.Module):
    """ResNet-50 fine-tuned for real/fake binary classification.

    Backbone: torchvision ResNet-50 pretrained on ImageNet-1K.
    Head: replace fc(2048→1000) with Linear(2048→2) + softmax.

    At inference the backbone can be frozen (feature extractor mode) or
    fully fine-tuned. Default: backbone frozen, head trained.
    """

    def __init__(self, freeze_backbone: bool = True) -> None:
        super().__init__()
        backbone = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V1)

        if freeze_backbone:
            for p in backbone.parameters():
                p.requires_grad_(False)

        # Replace classification head
        in_feats = backbone.fc.in_features  # 2048
        backbone.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_feats, 2),
        )
        self.backbone = backbone

    def forward(self, image: torch.Tensor) -> Dict[str, torch.Tensor]:
        # ResNet expects inputs normalized to ImageNet stats; convert from [-1,1]
        img = (image + 1.0) * 0.5  # [-1,1] → [0,1]
        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=img.device).view(1, 3, 1, 1)
        img = (img - mean) / std

        img_224 = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        logits = self.backbone(img_224)          # (B, 2)
        probs = torch.softmax(logits, dim=-1)    # (B, 2)
        p_fake = probs[:, 1].mean()              # class 1 = FAKE
        score = logits[:, 1].mean()              # raw logit

        return {
            "score": score,
            "p_fake": p_fake,
            "verdict": (p_fake > 0.5).float(),
            "logits": logits,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time
    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    batch = torch.randn(2, 3, 224, 224, device=device) * 0.5

    for cls, name in [
        (CLIPDetector, "CLIPDetector"),
        (DIRE_Lite, "DIRE_Lite"),
        (ArtifactCNN, "ArtifactCNN"),
    ]:
        model = cls().to(device).eval()
        t0 = time.time()
        with torch.no_grad():
            out = model(batch)
        ms = (time.time() - t0) * 1000
        print(f"{name}: p_fake={out['p_fake'].item():.4f}  verdict={out['verdict'].item():.0f}  ms={ms:.1f}")

    print("Baselines smoke test PASSED.")
