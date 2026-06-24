# DCD Uniqueness Certificate
## Version: 1.0 | Date: 2026-06-24 | Status: Phase 1

---

## Novelty Claim 1: Dual-Branch Compression Divergence as a Detection Signal

### What it is
DCD defines fake-image detection as a score computed from the difference between two opposing compression losses: a physics compressor (PC) that reconstructs from physical scene descriptors and a generator compressor (GC, a VAE trained exclusively on synthetic images). The score DCD = norm_physics - norm_generator exploits a structural asymmetry: real images compress efficiently under physics representations (self-consistent depth/normals/lighting) but poorly under the generator's latent manifold; generated images do the opposite. The sign of the difference is the detection signal.

### Nearest prior art
- **DIRE (Wang et al. 2023):** Uses reconstruction error from a diffusion model as a detection signal — a single-branch compression residual. Only the diffusion residual is used; there is no opposing compressor establishing what the image "should" compress to from the other direction.
- **Grag et al. (2021) / Wang et al. (2020):** Train binary classifiers on GAN fingerprints or CNN artifacts — discriminative features learned from examples, not compression residuals.
- **CLIP-based probes (UFD, Ojha et al. 2023):** Use a pretrained vision-language backbone's feature space, not any compression mechanism.

### Why DCD is different
Every prior method uses a single signal — either a reconstruction residual from one side (DIRE: diffusion residual only) or a learned discriminative feature (UFD, artifact classifiers). DCD is the first method to place two compressors in explicit opposition, where each branch measures the image's incompressibility under the other domain's latent structure. This makes the detection signal structurally contrastive: an adversarial perturbation that reduces one loss must increase the other to maintain the detection gap, which is a harder joint optimization problem than attacking a single-branch baseline. The dual-branch architecture is not an ensemble of two detectors — it is a single score derived from the signed difference, which also eliminates the calibration drift that affects single-branch residuals when the image distribution shifts.

---

## Novelty Claim 2: Physics-Branch Attention Decoder (PBAD) with Gate Entropy as a Secondary Detection Signal

### What it is
PBAD replaces the standard single-path CNN decoder in the physics reconstructor with three parallel branch decoders — one per physics modality (depth, surface normals, illumination) — each independently reconstructing the full RGB image from only its own signal. A lightweight per-pixel softmax attention gate (9→32→3 channel CNN) assigns a probability weight to each branch per pixel, forcing a hard routing commitment. For real photographs the gate cleanly specializes by pixel type (depth for edges, lighting for flat surfaces, normals for shading transitions) and reconstruction loss stays low. For generated images, locally inconsistent physics signals mean no single branch produces a correct RGB estimate in inconsistent regions and the gate cannot find a coherent routing assignment — physics_loss rises at exactly those pixels. The gate entropy (Shannon entropy of the 3-branch softmax weights per pixel, averaged over the image) provides a secondary detection signal: real images produce low-entropy (confident) gates; generated images produce high-entropy (uncertain) gates.

### Nearest prior art
- **Mixture-of-Experts (MoE) gating (Shazeer et al. 2017 and descendants):** Learned routing over expert subnetworks for capacity scaling. MoE gates route entire tokens/examples to expert networks for efficiency; they do not operate on multi-modal physics signals, do not produce per-pixel routing, and gating entropy is not used as an output signal — it is a training regularizer at most.
- **Attention-gated feature fusion (Oktay et al. 2018, medical imaging):** Attention gates in U-Net architectures for soft feature selection across encoder stages. These gate across depth levels of the same encoder, not across semantically distinct physics modalities each reconstructing the full output independently.
- **Physics-informed neural networks (PINNs):** Incorporate physical equations as loss terms. They do not use competing reconstructors from modality-separated physical descriptors, and no detection application.

### Why DCD is different
No prior work in deepfake detection or image forensics uses multi-modal physics reconstructors in a per-pixel routing architecture and treats gate entropy as a detection feature. The key distinction from MoE gating is semantic: DCD's branches are not capacity partitions — each branch is a complete, standalone reconstructor for a physically meaningful modality (depth alone can reconstruct image structure; normals alone can reconstruct shading; lighting alone can reconstruct illumination patterns). The gate's job is to decide, per pixel, which physical explanation is most authoritative. For generated images, no physical explanation is authoritative in locally inconsistent regions — the gate's uncertainty (high entropy) is a direct measurement of physical inconsistency, not a proxy. This entropy signal is diagnostic and interpretable: a high-entropy region in the gate map identifies the specific spatial location and modality of the physical inconsistency in a generated image.

---

## Novelty Claim 3: Percentile-Rank Normalization (PRN) for Branch-Equalizing Score Fusion in Dual-Compressor Detection

### What it is
PRN replaces the standard min-max normalization of the two raw loss values with an empirical CDF mapping (1000-point quantile grid, 0.5% tail clip) fit separately for each compressor branch on a held-out calibration set. Each raw loss is mapped to its percentile rank within its own branch's calibration distribution before the subtraction DCD = norm_physics - norm_generator. This guarantees both branches produce approximately U[0,1] outputs, maximizing dynamic range of the DCD score and making the subtraction distributional-equalized rather than unit-biased.

### Nearest prior art
- **Isotonic regression calibration (Zadrozny & Elkan 2002; Niculescu-Mizil & Caruana 2005):** Maps a single classifier's raw score to calibrated probabilities using a monotone fit. Applied to a single output, not used to equalize two independent branches before fusing them by subtraction.
- **Quantile normalization (genomics, Bolstad et al. 2003):** Equalizes distributions across samples by mapping to a common reference quantile distribution. Applied across samples (columns) in gene expression matrices, not across two mechanistically distinct branches of a detection pipeline, and not designed to maximize the dynamic range of a signed difference score.
- **Probability calibration in detection systems:** Platt scaling, temperature scaling — all single-branch calibration, applied after fusion, not designed to equalize two branches before subtraction.

### Why DCD is different
PRN is applied before score fusion, not after. Its specific purpose is to equalize the distributional shape of two mechanistically heterogeneous loss values (an L1+perceptual reconstruction loss from a physics-domain model, and an MSE reconstruction loss from a generative VAE) so that their raw-unit subtraction produces a meaningful signed difference. Without PRN, the branch with the wider raw-unit range dominates the DCD score regardless of discriminative content — a systematic bias that no post-fusion calibration can fully undo. PRN eliminates this bias by construction (both outputs become approximately U[0,1]) while provably preserving detection ordering (monotone transform, AUC cannot decrease). No published detection system uses pre-fusion percentile-rank normalization to equalize two opposing compressor branches. The combination of the dual-branch architecture (Claim 1) plus pre-fusion equalization (Claim 3) is novel as a system design, not merely as individual components.
