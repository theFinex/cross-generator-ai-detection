# Oracle Batch 3 — Agent 9: IMPACT MAXIMIZER
# IDs: B3A9-1 through B3A9-4
# Date: 2026-06-24 | Meadows Level 5+ only

---

## B3A9-1 — SPECTRAL PHYSICS-UNCERTAINTY GATE
**Meadows Level: L6 (Information Flows)**
**Impact: 8/10**

### What DCD currently misses
DCD uses physics_loss as a scalar — a single aggregate of how badly the reconstructor fails. It does not use WHERE the reconstructor fails (spatial error map) or HOW UNCERTAIN the physics estimators are about their own outputs. MiDaS and Omnidata both have implicit uncertainty: depth estimators produce smooth outputs in textured regions and noisy outputs in untextured regions; normal estimators are uncertain near object boundaries. This uncertainty is already computed inside the forward pass but is thrown away before physics_loss is formed.

Generated images have a known failure mode: physics estimators produce physically plausible but INCONSISTENT feature patches (depth says surface curves away, normals say it curves toward the camera, illumination says it is lit from neither direction). The DISAGREEMENT between per-pixel estimator certainty and the reconstruction error distribution is a richer signal than either alone.

### Mechanism
1. Extend the PBAD reconstructor to output a per-pixel uncertainty map U(x,y) alongside the RGB reconstruction. U is the mean absolute deviation of the three branch decoders' outputs BEFORE the attention gate weights them — it measures how much the branches disagree at each pixel.
2. Compute a weighted physics_loss: `physics_loss_weighted = mean(|recon - image| * (1 + alpha * U))` where alpha is a learned scalar (initialized to 1.0, trained jointly with PBAD on the calibration set).
3. Add a second signal: `uncertainty_coverage = mean(U) / std(U)`. Real images: high-confidence regions dominate (U is low and uniform). Generated images: high-uncertainty patches cluster at physically inconsistent regions (U is high and spatially clustered). This ratio is content-independent — it works for faces, landscapes, and abstract compositions equally.
4. Wire uncertainty_coverage as feature 13 in the multi-scale aggregation (alongside the existing 11 DCD scores and PBAD gate_entropy as feature 12).

### Expected delta
- AUC-ROC on JPEG Q<40 inputs: +0.06 to +0.10 (this is the regime where physics estimator noise currently inflates physics_loss for real images indiscriminately — the weighted loss suppresses noise-driven uncertainty and amplifies genuine inconsistency-driven uncertainty)
- Overall AUC-ROC: +0.03 to +0.06
- No architecture change to PC or GC. PBAD already computes per-branch outputs — this is a 12-line forward-pass extension.

### Why current DCD misses this
The PBAD gate_entropy is a SUMMARY statistic of branch disagreement across the whole image. Uncertainty weighting acts LOCALLY — it upweights the loss exactly where the physics is inconsistent, not just flags that inconsistency occurred somewhere. Scalar aggregation destroys spatial discriminability that the compressor already computed.

---

## B3A9-2 — SPECTRAL LOSS REPLACEMENT FOR GC (HIGH-FREQUENCY FIDELITY)
**Meadows Level: L5 (Rules — change the loss function rule)**
**Impact: 8/10**

### What DCD currently misses
The GC trains on MSE reconstruction loss. MSE is a frequency-blind L2 metric: it minimizes pixel-level average error, which means it disproportionately optimizes for low-frequency content (smooth regions, global illumination) and systematically underweights high-frequency content (edges, fine texture, noise patterns). Generated images — especially diffusion models — have characteristic high-frequency fingerprints: GAN ringing at edges, diffusion process residual noise, upsampling grid artifacts. An MSE-trained VAE latent space learns to compress LOW-frequency structure efficiently for all images (real and fake alike), erasing exactly the most discriminative signal.

### Mechanism
Replace the GC training loss with a multi-scale spectral loss:

```
L_GC = alpha * MSE(recon, original)              # low-frequency anchor
      + beta  * L_spectral(recon, original)       # high-frequency fidelity
      + gamma * L_KL                              # VAE regularization

L_spectral = mean(|FFT2(recon) - FFT2(original)|)
             weighted by frequency mask W(f) = 1 + k * (f / f_max)^2
```

The frequency mask W(f) applies linearly increasing weight to higher spatial frequencies. This forces the VAE latent space to encode high-frequency structure to reconstruct faithfully. Generated images that fail to reproduce their own high-frequency artifacts under this stricter objective will have higher generator_loss than under MSE.

Hyperparameters: alpha=1.0, beta=0.5, gamma=0.001, k=3.0. All trainable on the calibration set with a grid search over [0.1, 0.5, 1.0, 2.0] for beta and [1, 3, 5] for k.

Implementation: `torch.fft.fft2` on the GPU, no new dependencies.

### Expected delta
- generator_loss gap (mean_real - mean_fake): +0.015 to +0.030 absolute (high-frequency artifacts are the strongest real-vs-fake discriminant for diffusion models specifically)
- AUC-ROC on diffusion-family generators (SD2.1, SDXL, Flux): +0.04 to +0.08
- AUC-ROC on GAN-family generators: +0.01 to +0.03 (GAN ringing is already partly captured, marginal improvement)
- Combined with PRN normalization: the wider generator_loss gap feeds directly into wider DCD IQR, improving threshold stability

### Why current DCD misses this
The ADD explicitly notes "MSE is known to cause VAE latent spaces to overfit to low-frequency image content" (10x_audit.md, P2 hidden gap). The fix is a direct rule change to the loss function — no theory change, no architecture change. The GC retains its role as a neural-generation-specific compressor; it simply becomes a more discriminating one by measuring the thing generators fail to reproduce (their own high-frequency artifacts) rather than the thing they succeed at (global structure).

---

## B3A9-3 — CONTENT-CONDITIONED BRANCH TRUST GATING
**Meadows Level: L5 (Rules — change the score operator rule)**
**Impact: 7/10**

### What DCD currently misses
DCD_score = norm_physics - norm_generator treats both branches as having equal and symmetric reliability for all images. This is structurally false:
- **PC reliability** is highest for outdoor scenes (rich depth gradients, strong directional illumination, visible normals), medium for indoor scenes, and lowest for closeup portraits where depth is nearly uniform and lighting is fill-flash.
- **GC reliability** is highest for faces (11 generator families include 600K face images) and lowest for uncommon domains (technical diagrams, medical images, satellite imagery).

Flat subtraction averages over these asymmetries. An image with PC-favorable content gets the same treatment as one where PC is noisy — the noisy case compresses the effective DCD IQR without contributing detection power.

### Mechanism
Insert a lightweight content classifier (MobileNetV3-Small, 2.5M params, ~8ms) between preprocessing and score computation. The classifier outputs a soft content vector C ∈ R^5 (face, outdoor, indoor, closeup, other) normalized to sum to 1.

Replace the fixed subtraction with a content-conditioned weighted score:

```
w_physics(C)   = softmax(W_p @ C + b_p)    # learned 5→1 gating weight
w_generator(C) = 1 - w_physics(C)

DCD_score_gated = w_physics(C) * norm_physics - w_generator(C) * norm_generator
```

W_p and b_p (6 parameters) are trained on the calibration set alongside the existing aggregation weights. The content classifier itself is pretrained on ImageNet and frozen — only the gating weights are trained.

Crucially: when C is uniform (the classifier is uncertain about content type), w_physics → 0.5 and the gated score reduces exactly to the current flat subtraction. The gate can only help.

### Expected delta
- AUC-ROC on face images: +0.01 to +0.03 (faces already well-covered; marginal)
- AUC-ROC on outdoor scenes: +0.02 to +0.05 (PC is most reliable here, currently underweighted)
- AUC-ROC on closeup portraits with diffuse lighting: +0.03 to +0.06 (PC is weakest here — current flat subtraction lets noisy PC drag the score toward zero; gating suppresses the noisy branch)
- Overall AUC-ROC: +0.02 to +0.04
- Latency overhead: +8ms (within multi-scale budget)

### Why current DCD misses this
The 10x_audit.md flags this as a wrong assumption: "if the two branches have asymmetric reliability depending on image content, then a content-conditioned gating function would be a strictly better aggregation than flat subtraction." The current ADD implements no content awareness at any stage — the same scalar subtraction is applied to faces, landscapes, and abstract compositions identically. This is the correct target for L5: change the RULE that says "both branches are always equal."

---

## B3A9-4 — END-TO-END JOINT FINE-TUNING OF PHYSICS RECONSTRUCTOR + ESTIMATORS ON CONTRASTIVE SIGNAL
**Meadows Level: L2 (Paradigm — from frozen-oracle to contrastively-sharpened physics)**
**Impact: 9/10**

### What DCD currently misses
The PC is built on a foundational assumption: MiDaS, Omnidata, and DPT-Illumination are treated as frozen black-box oracles that produce the best possible physics features. The reconstructor then learns to map those features back to images. The chain is:

```
image → [frozen estimators] → physics_features → [trained reconstructor] → recon → physics_loss
```

The physics features are never optimized for the detection task. The estimators were trained on real-world depth/normal/illumination datasets for regression accuracy — not for MAXIMIZING the physics_loss gap between real and fake images. There exist directions in the physics feature space that are highly discriminative for real-vs-fake (where generator inconsistencies cluster) but that generic regression-trained estimators do not emphasize because those directions are not what reduces their validation MSE.

### Mechanism
Add a CONTRASTIVE SHARPENING STAGE as a post-training phase (does not change the core PC architecture or theory):

1. Take the fully trained PC (estimators frozen, reconstructor trained on real images per ADD Section 2.4).
2. Unfreeze ONLY the final two layers of each estimator (MiDaS last transformer block, Omnidata final conv stack, DPT-Illumination final head). Everything else stays frozen.
3. Run a contrastive fine-tuning pass on 50K real + 50K generated images:

```
L_contrastive = -log(sigmoid(physics_loss_fake - physics_loss_real - margin))
margin = 0.02  # force a minimum gap of 0.02 between distributions
```

This is a pairwise ranking loss: for every (fake, real) pair in the batch, the fine-tuned estimator layers are updated to push physics_loss_fake higher and physics_loss_real lower. The interior of the estimators remains frozen — only the output layers shift their feature emphasis to directions that maximally discriminate real from fake.

4. After fine-tuning, re-evaluate on the held-out calibration set. If physics_loss gap increases AND real-image physics_loss does not increase (i.e., the estimators are sharpening discrimination, not inflating all losses), accept the fine-tuned heads. Otherwise reject.

Training cost: ~2h on an A100 for 100K images × 3 epochs with only ~500K unfrozen parameters per estimator head.

### Why this is a paradigm shift (L2), not just an engineering change
Current DCD paradigm: physics signals are ground truth; the system's job is to measure how well an image fits them.
New paradigm: physics signals are INSTRUMENTS whose sensitivity can be tuned toward the real-vs-fake discrimination axis without losing their physical grounding.

The gap between these two paradigms is the gap between a spectrometer used off-the-shelf and one calibrated to a specific analyte. The instrument is the same; the calibration changes what it measures best. No generator can escape this because the contrastive sharpening does not train on "what generators produce" — it trains on "where generators fail to be physically consistent," which is generator-architecture-independent by the core DCD theory.

### Expected delta
- physics_loss gap (mean_fake - mean_real): +0.030 to +0.060 absolute (vs. current target of ~0.08 gap; this is a 37-75% improvement in the gap that drives all downstream performance)
- AUC-ROC (PC branch alone): +0.05 to +0.10
- AUC-ROC (full DCD pipeline): +0.04 to +0.08
- JPEG Q<40 robustness: +0.04 to +0.07 (fine-tuned estimator heads learn to suppress compression-noise-driven variance in favor of structural inconsistency — the main failure mode on degraded inputs)

### Why current DCD misses this
The ADD explicitly states "pretrained estimators are the ceiling" as an assumption that might be wrong (10x_audit.md). The frozen-oracle rule is an implementation conservatism, not a theory requirement. The theory only requires that the physics compressor is trained on real images and measures physical consistency — it does not require that the estimators are static. Contrastive sharpening preserves both properties: the fine-tuned heads still produce physically meaningful features (they are only the output layers of regression-trained networks), and the reconstructor is still trained only on real images. The theory is entirely intact.

---

## HIGHEST-IMPACT PROPOSAL SUMMARY

**B3A9-4 — End-to-End Contrastive Sharpening of Physics Estimator Heads**
Impact: 9/10 | Meadows Level: L2

This is the single change that makes DCD v1 look primitive. Every other upgrade (PRN, PBAD, spectral loss, content gating) operates on the OUTPUTS of the physics compressor. B3A9-4 sharpens the compressor itself — the instrument generating all downstream signal. A 37-75% increase in the physics_loss gap propagates through every subsequent stage: wider PRN IQR, sharper PBAD gate entropy, more stable threshold, better-calibrated P(fake). It also directly addresses the JPEG Q<40 degradation failure mode, which is the primary real-world deployment gap. Cost is 2h training, no inference overhead, no architecture change, no new dependencies. The core theory is untouched.

The only implementation risk is that contrastive sharpening could overfit estimator heads to the synthetic training distribution (making PC brittle to generator-family shift). This is mitigated by: (a) only unfreezing output layers (2 layers of ~500K params each), (b) the accept/reject gate on calibration performance, (c) the margin constraint in the contrastive loss which prevents the heads from collapsing to a trivial solution.
