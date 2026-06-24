# SOTA Context for DCD Design

## What we are beating (verified as primary baselines)
1. UniversalFakeDetect (Ojha et al. 2023): CLIP ViT-L/14 linear probe, ~75-85% cross-generator AUC
2. DIRE (Wang et al. 2023): diffusion reconstruction error, strong on diffusion fakes, slow (~2s/image)
3. LSDA (2024): large-scale diffusion-aware, ~78-84% cross-generator AUC
4. Artifact-CNN: ResNet50 binary classifier, ~55-65% cross-generator AUC

## Primary metrics to beat
- Cross-generator AUC: train on GAN families, test on diffusion (and vice versa). Current best: ~85%
- Compressed-input AUC (JPEG Q40): current best drops ~12-15% from uncompressed
- Adversarial AUC (PGD ε=8/255): no published robust baseline
- Inference latency: DIRE ~2000ms/image. Target: <200ms

## Key unsolved gaps in SOTA
- GAP-1: Cross-generator generalization
- GAP-2: Compression robustness
- GAP-3: Adversarial robustness
- GAP-5: Real-time KYC throughput
- GAP-7: Calibrated confidence for legal use
