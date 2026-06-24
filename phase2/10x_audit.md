# 10X Audit — DCD
# Version: 1.0 | Date: 2026-06-24 | Status: Phase 2 Input

CONSTRAINT: The dual-compressor core theory is LOCKED. Upgrades must work WITHIN this framework.

---

## What does a 10x better DCD look like?

1. **Adversarially-hardened GC with asymmetric attack surface**: The GC trains with PGD-style adversarial examples so that a white-box attacker cannot jointly suppress both branches with a single perturbation. PC remains frozen — this asymmetry means any adaptive attack must optimize against two structurally independent objectives simultaneously, which is strictly harder than a single-objective attack.

2. **Physics-branch cross-consistency loss**: Instead of only measuring reconstruction error (can the image be reconstructed from its physics features?), add a forward cross-prediction term: use the depth map to predict where shadows should fall, then compare to the DPT-Illumination output. Inconsistency between predicted and observed physics signals is a second independent detection channel that requires no training on synthetic images at all.

3. **Per-pixel anomaly map output**: Instead of a single scalar DCD score, surface the pixel-level delta between physics reconstruction error and generator reconstruction error as a spatial map. This enables localized forensics (which region of the image was synthesized), improves explainability for legal/KYC use, and gives the aggregation layer richer features than 11 scalar scores.

4. **Calibration-aware drift detection on BOTH branches**: The current KS-test monitors only the GC branch score distribution. Adding a parallel KS-test on the PC branch distribution catches real-image distribution drift (new sensors, new ISP pipelines, new transcoding) that silently erodes calibration accuracy without triggering the existing monitor.

5. **Rendered-image disambiguation branch**: A lightweight binary classifier (trained on Blender/Unreal renders vs. neural outputs) inserted as a pre-gate. Images routed to the render branch bypass DCD and receive a dedicated score. This eliminates the structural blind spot that causes near-zero DCD scores on photorealistic 3D renders, which currently forces a random-chance verdict on an entire growing image class.

---

## What assumptions must be wrong for 10x to be possible?

1. **Physics compressor assumption — "pretrained estimators are the ceiling"**: The current PC uses MiDaS + Omnidata + DPT as frozen black boxes. The assumption is that their output quality is fixed and the reconstructor can only learn from whatever those estimators produce. If this is wrong — if fine-tuning the estimators jointly with the reconstructor on a real-vs-synthetic contrastive signal could sharpen the physics features specifically in the directions that discriminate real from fake — then PC discrimination power could increase substantially without changing the theory.

2. **Generator compressor assumption — "a single VAE latent space covers all generators"**: The GC trains on 11 generator families and hopes the learned latent structure generalizes to unseen architectures. The assumption is that all neural generators share a common compressibility signature. If this is wrong — if different generator families (GAN vs. diffusion vs. autoregressive) leave structurally different latent signatures that a single VAE averages out — then a mixture-of-experts GC (one per generator family, gated at inference) would compress each fake type more aggressively, widening the generator_loss gap for real images.

3. **Score computation assumption — "subtraction is the right operator"**: DCD_score = norm_physics - norm_generator. The assumption is that both branches carry equal and symmetric information, so their difference is the correct decision statistic. If this is wrong — if the two branches have asymmetric reliability depending on image content (e.g., PC is highly reliable for outdoor scenes, GC is highly reliable for faces) — then a content-conditioned gating function (which branch to trust more for which image region or category) would be a strictly better aggregation than flat subtraction, with no change to the core dual-compressor theory.

---

## Current State Audit

**Strengths — preserve these:**
- Structural generator-agnosticism: the LOCAL vs. GLOBAL causation argument holds for every current and foreseeable neural generator architecture. This is the durable moat.
- PC is permanently frozen: no training signal can corrupt the physics side. This is both an adversarial-robustness property and a reproducibility guarantee.
- PRN normalization (promoted, Phase 1): equalized branch dynamic ranges, widened IQR, no AUC regression possible by construction.
- PBAD attention gate (promoted, Phase 1): per-pixel branch routing surfaces local physics inconsistencies that a flat decoder averages away. Gate entropy is a free secondary signal.
- Speed: 215ms multi-scale is 10x faster than DIRE (~2000ms) while matching or exceeding its AUC.
- Calibrated output (P_fake + CI): most competing detectors output raw logits; isotonic regression + bootstrap CI is deployment-ready.

**Known gaps (from evo log and Phase 1 handoff):**
- JPEG Q<40 and <128px inputs inflate physics_loss for real images, compressing DCD scores toward zero and degrading detection confidence. Multi-scale partially mitigates but does not fix the root cause.
- Photorealistic renders (Blender Cycles, Unreal Lumen, NeRF) produce near-zero DCD scores — physics is self-consistent AND the GC fails to compress unfamiliar structure. Random-chance verdict on this class.
- White-box PGD attack can jointly suppress both branches: GC has no adversarial training, and the partial protection from a frozen PC is insufficient against adaptive attackers with local access.
- Calibration staleness: normalization CDFs and isotonic regression are fixed at calibration time. Silent score collapse on distribution drift has no visible error signal in the current system.

**Hidden gaps (discovered by reading ADD carefully):**
- The KS-test drift trigger monitors the GC branch DCD score distribution, not the raw generator_loss distribution and not the PC branch at all. A real-image population shift (new camera sensor, new ISP, heavy transcoding pipeline) that inflates physics_loss without changing generator_loss would not trigger adaptation. The KS-test is a single-branch, score-level monitor — it misses half the drift surface.
- The calibration set (10K real + 10K synthetic, Section 8.3) is used for four distinct purposes: normalization constants, threshold selection, isotonic regression fit, and bootstrap CI construction. These are not independent splits. Overfitting to calibration set statistics is a hidden risk, especially for the isotonic regression which is non-parametric and can memorize its training distribution.
- The multi-scale aggregation uses learned linear weights trained on the same calibration set (Section 5.4). 12 parameters on 20K samples is low-risk individually, but combined with isotonic regression and threshold selection, the calibration set is doing heavy lifting — any distributional mismatch between calibration and deployment silently degrades all three downstream components at once.
- The GC trains on MSE reconstruction loss (Section 3.4 inference note: KL dropped at inference). MSE is known to cause VAE latent spaces to overfit to low-frequency image content and underfit high-frequency detail. Generated images often have characteristic high-frequency artifact signatures (GAN ringing, diffusion noise patterns) that MSE-trained VAEs may compress just as poorly as real images, weakening the generator_loss separation.
- PBAD branch diagnostics produce gate_entropy as a secondary signal, but this signal is currently not wired into the calibration or aggregation stages — it is available but unused. A high-entropy gate (genuine physics inconsistency) on an image with a near-zero DCD score is a strong secondary fake indicator that the current pipeline discards.

**Decay state — what degrades as generators improve:**
- The GC latent space is a snapshot of 11 generator families as of its training cutoff. Each new generator release (Flux, SD3, SDXL-Turbo successors) produces images that may not compress efficiently under the trained VAE, widening generator_loss for fake images by accident and inflating false-positive rates on the new family until an adaptation cycle runs. The LoRA adaptation mechanism exists but requires 1000 confirmed labeled samples — a cold-start problem for newly released generators.
- As physics simulators improve (NeRF quality, Gaussian Splatting, mesh-based rendering pipelines), the "photorealistic render" blind spot grows. More image classes will land in the near-zero DCD zone, increasing the fraction of inputs where the system effectively abstains.
- PRN calibration CDFs are built from the Phase 1 training distribution. As generator quality improves (lower reconstruction error under both compressors), physics_loss and generator_loss distributions shift closer together. PRN's percentile ranking will correctly map individual values but the IQR of DCD scores will compress, reducing threshold stability over time.

---

## Gap Classification per ADD Phase

**P1 Physics Compressor: WEAK**
The frozen pretrained estimators are structurally sound but their quality degrades on low-quality inputs (JPEG Q<40, <128px), directly inflating physics_loss for real images and compressing DCD scores. PBAD partially addresses this by sharpening inconsistency detection, but the root cause — estimator noise on degraded inputs — is unaddressed. The cross-consistency signal between physics outputs (depth-predicted shadow vs. DPT-Illumination) is entirely unexploited. The PC is the theory's strongest pillar but its current implementation does not fully realize the available signal.

**P2 Generator Compressor: BRITTLE**
Most urgent upgrade target. The GC is brittle in three independent ways: (a) MSE training loss underweights high-frequency artifact signatures that are diagnostic of specific generator families; (b) a single VAE latent space averages over structurally different generator architectures, weakening compression advantage for any individual family; (c) there is no adversarial robustness — white-box PGD can push generator_loss up for a fake image to simulate a real image, and the GC has no defense. The LoRA adaptation mechanism is sound but requires a cold-start corpus, creating a detection gap window for new generator releases.

**P3 DCD Score: WEAK**
Subtraction is the correct operator given the symmetric normalization, but two gaps exist. First, the PBAD gate_entropy signal is produced but not incorporated — a high-entropy gate on a borderline DCD score carries strong independent information that is currently discarded. Second, the calibration set is overloaded: normalization + threshold + isotonic + bootstrap + aggregation weights all fit on the same 20K samples. No held-out split exists to validate whether the calibration pipeline generalizes or is overfitting to the calibration distribution.

**P4 Multi-Scale: MISSING**
The face crop strategy (8 crops: full face, 4 regions, 3 boundary) is well-designed for face images. For non-face images, the fallback is 8 random 256x256 crops — structurally uninformed. There is no content-adaptive crop selection for non-face images (no salient region detection, no edge/texture-density-guided crop placement). For images where the generated region is a small fraction of the frame (inpainting, partial synthesis), random crops have a high probability of landing on unmodified real regions, weakening detection. This is a missing capability, not a weak one.

**P5 Calibration: BRITTLE**
The calibration architecture has two brittleness points. First, the KS-test drift monitor operates only on the GC branch — PC branch drift (real-image population shift from new sensors/ISPs) is invisible and will silently corrupt normalization. Second, the normalization constants, isotonic regression, and aggregation weights are all fixed at calibration time with no periodic recalibration trigger. Monthly recalibration is recommended in the ADD but not enforced — in production, this means calibration staleness is guaranteed to grow without bound until a manual intervention cycle.

**P6 Adaptation: EXPIRING**
The LoRA adaptation mechanism is correctly scoped (GC only, rank-8, 1-epoch hard cap, AUC regression gate). However, it is expiring because: (a) it requires 1000 confirmed labeled samples from the new distribution — a cold-start gap of unknown duration for fast-release generator families; (b) stacked LoRA adapters with mixture-of-experts gating are specified but not designed — the inference-time gating mechanism for selecting which adapter to activate is undefined; (c) the adapter only updates the GC encoder, not the calibration statistics, meaning an accepted adapter that improves raw GC separation will produce unnormalized scores until a manual recalibration cycle runs.

---

## Dominant Gap Type and Most Urgent Upgrade

**Dominant gap type: BRITTLE**

P2 (Generator Compressor) is the most urgent upgrade. It is the only component that is both BRITTLE and sits on the detection-signal-generating side of the pipeline. The PC brittleness on low-quality inputs is bounded and partially mitigated. The calibration brittleness is a reliability concern but degrades gracefully. The GC brittleness is active: a white-box attacker can defeat it today, new generator releases create cold-start detection gaps immediately, and MSE training systematically underweights the most discriminative high-frequency artifact signatures. Every other phase's output quality depends on the GC producing a well-separated generator_loss distribution — when the GC is weak, all downstream phases (score, calibration, adaptation) amplify that weakness rather than correcting it.

**Priority order for Phase 2:**
1. P2 GC — adversarial training + perceptual/spectral loss replacement for MSE
2. P5 Calibration — dual-branch KS monitoring + calibration set split discipline
3. P4 Multi-Scale — content-adaptive crop selection for non-face images (salient region guidance)
4. P3 Score — wire PBAD gate_entropy into aggregation as feature 12
5. P1 PC — cross-consistency signal between estimator outputs as secondary physics channel
6. P6 Adaptation — cold-start protocol (semi-supervised labeling pipeline) + adapter-triggered recalibration
