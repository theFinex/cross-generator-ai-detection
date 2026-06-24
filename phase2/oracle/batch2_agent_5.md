# DCD Phase 2 Oracle — Batch 2, Agent 5 (Lateral Provocateur)
# Generated: 2026-06-24

---

## B2A5-1
**Name:** Physics Loss as Residual Gate, Not Reconstruction Target
**Target ADD Phase:** Phase 1 — Section 2.3 / 2.4 (Physics Reconstructor)
**PO Source:** PO 1 — The physics compressor should NOT try to reconstruct the image.

**Mechanism:**
The current PC reconstructor is trained to minimize L1 + perceptual loss between its RGB output and the original image. This means it is rewarded for accurate reconstruction — the physics_loss signal is the failure to reconstruct. Flip the objective: train the reconstructor to produce a RESIDUAL map (original minus physics-predicted), not a reconstruction. The detection signal becomes the L2 norm of this residual map's spatial structure (not its magnitude). For real images, the residual is spatially random (noise-floor); physical features fully explain the image, leaving no structured pattern. For generated images, the residual retains structured content — generator-specific texture, frequency signatures, and attention-pattern artifacts that physics cannot explain. The loss used for detection at inference becomes `structure_loss = spatial_autocorrelation(residual)` or equivalently the L2 power in non-DC DCT bins of the residual, not the reconstruction error itself.

At training time, the reconstructor is still trained on real images, but the target is now to explain as much spatial structure as possible — the held-out power in high-frequency residual bins becomes the physics score. No architectural change required; only the inference scoring function changes. The ADD pipeline replaces `physics_loss = L1(recon, image)` with `physics_loss = dct_high_freq_power(image - recon)`.

**Why not obviously correct:**
Reconstruction loss is the natural signal — the whole design rationale in ADD Section 2.1 is that "real images reconstruct faithfully." Switching to residual structure measurement looks like it weakens the signal because residual power conflates two things: genuine physics inconsistency AND normal reconstruction error from a limited model. A reviewer would say "the residual just measures how good your decoder is, not how physically consistent the image is." The non-obvious insight is that structured residuals are specifically generator-fingerprints: diffusion models leave characteristic frequency residuals that are spatially correlated in a non-random pattern, while real-image residuals are spatially uncorrelated at all scales. Measuring autocorrelation instead of magnitude separates the two effects.

---

## B2A5-2
**Name:** GC Trained on Real Images as Hard Negatives via Contrastive ELBO
**Target ADD Phase:** Phase 2 — Section 3.3 (GC Training Protocol)
**PO Source:** PO 2 — The generator compressor should be trained on REAL images, not fake ones.

**Mechanism:**
The current GC is trained with a strict "ZERO real images" rule. The design intention is that the VAE learns a latent manifold specific to generator structure. But this means the GC has never learned what to push AWAY from — it has only learned attraction. Replace the standard VAE ELBO with a contrastive ELBO where real images are used as explicit repulsors during training:

```
L_contrastive = L_ELBO(fake) + α * max(0, margin - KL(q_fake || q_real))
```

where `q_fake` = encoder posterior on a synthetic sample, `q_real` = encoder posterior on a paired real sample with similar semantic content (same subject class, matched via CLIP similarity). The second term pushes the real-image posterior AWAY from the fake-image posterior in KL space. The GC still only reconstructs fake images (decoder is never trained on real inputs), so the reconstruction signal is uncontaminated. But the latent geometry is shaped by real images as boundary markers.

At inference, `generator_loss` remains the reconstruction MSE, unchanged. The contrastive term only operates during training. The expected effect: the GC encodes fake images into a tighter, more distinctive manifold, and real images fall further outside it, increasing the separation between generator_loss distributions for real vs fake.

**Why not obviously correct:**
ADD Section 3.3 states "ZERO real images" as a critical rule: "Contamination would collapse the separation." This is the dominant design intuition. A reviewer will immediately flag this as violating the core training protocol. The non-obvious point is that "contamination" only applies to the reconstruction path — if a real image is used to shape latent geometry without ever training the decoder on it, the contamination concern does not apply. The analogy: in metric learning, hard negatives from a different class sharpen the boundary without changing what the encoder reconstructs. The risk is real (the margin hyperparameter requires tuning and mis-set margin can cause gradient conflict with the ELBO), which is exactly why the "never real images" rule exists as a safe default — but it sacrifices discriminative geometry.

---

## B2A5-3
**Name:** Agreement Suppression Term in DCD Score
**Target ADD Phase:** Phase 3 — Section 4.2 (DCD Score Computation)
**PO Source:** PO 3 — The score should punish when BOTH compressors agree.

**Mechanism:**
The current DCD score is `norm_physics - norm_generator`, a pure difference. When both compressors produce LOW loss (both agree the image is "easy"), the score is near zero — which the ADD classifies as uncertain. This conflates two completely different situations: (a) a genuinely ambiguous image, and (b) a photorealistic render or adversarially crafted image that satisfies both compressors simultaneously.

Replace the score formula:

```
DCD_score = (norm_physics - norm_generator) * (1 + γ * agreement_penalty)

agreement_penalty = 1 / (|norm_physics - norm_generator| + ε)  if both < θ_low
                  = 0  otherwise
```

Where `θ_low = 0.3` (both losses in the low-confidence zone). When both compressors agree AND both are low, the agreement_penalty amplifies the score AWAY from zero — a small existing difference is magnified, forcing a verdict. When both compressors are high (both agree the image is hard), this is a real anomaly signal too: raise P(fake) directly via a secondary path.

Simplified implementation: add a third input to the logistic aggregation in Section 5.4 — the feature `agreement_score = -|norm_physics - norm_generator|` — so the learned weights can capture this interaction without a handcrafted formula.

**Why not obviously correct:**
The obvious reading of "both compressors agree" is "both got the same answer — therefore confident, not uncertain." Penalizing agreement sounds like it destroys the detection signal. The non-obvious insight is that in the DCD framework, agreement is the adversarial success condition: the only way to fool DCD is to satisfy BOTH compressors simultaneously. A score that is hardest to fool is one that actively resists the state where both losses are simultaneously satisfied. This requires accepting some false positives on genuinely ambiguous real images, which is why it was not baked into the baseline — it requires threshold recalibration.

---

## B2A5-4
**Name:** Hallucination Divergence Score (HDS) via Counterfactual Physics Injection
**Target ADD Phase:** Phase 1 + Phase 3 — Sections 2.5 and 4.2
**PO Source:** PO 4 — Don't compare reconstruction losses — compare what the compressors HALLUCINATE.

**Mechanism:**
The current design compares how well each compressor reconstructs the image. PO 4 proposes comparing what each compressor INVENTS when given the other compressor's signal.

Concretely:

1. Run the PC normally: extract depth, normals, lighting from the image. Then feed those physics features into the GC's decoder (cross-branch decoding). The GC decoder produces a "hallucinated" image from physics features it was never trained to decode.

2. Run the GC normally: encode the image to latent z. Then feed z into the PC's reconstructor as a substitute for physics features (zero-pad to 7ch or project via a linear adapter). The PC produces a "hallucinated" image from generator latent structure it was never designed to decode.

3. Detection score: `HDS = ||GC_hallucination - PC_hallucination||_F` — the Frobenius distance between the two cross-branch hallucinations.

For real images: PC physics features encode genuine physical structure; GC latent encodes a compressed but coherent scene. Both hallucinations produce something resembling the original image (from different perspectives). HDS is LOW.

For generated images: PC physics features are inconsistent (see ADD Section 2.6 — "generator invented plausible-looking local texture without enforcing global physical consistency"). GC latent encodes generator-specific global context. The two hallucinations diverge strongly. HDS is HIGH.

This requires two small trainable cross-adapters (PC-features → GC-decoder, GC-latent → PC-decoder) trained simultaneously with the main components on real images only. No change to the main compressor architectures.

**Why not obviously correct:**
Both cross-branch adapters must be trained, adding complexity and potential failure modes if the adapters overfit. More fundamentally, it seems circular: if the adapters can translate between the two domains, why would they diverge on fake images? The non-obvious mechanism is that the ADAPTERS are trained on real images only — they learn real-world co-occurrence statistics between physical structure and generator-latent-like features. On fake images, the adapters are presented with inputs that violate these co-occurrence statistics (inconsistent physics features, unusual latent geometry), producing incoherent outputs. The divergence is a measure of how far each branch's signal violates the cross-domain statistics learned from real images — a fundamentally different signal from reconstruction error.

---

## B2A5-5
**Name:** Spatial DCD Map with Region-Level Verdict Aggregation
**Target ADD Phase:** Phase 4 — Section 5 (Multi-Scale Extension)
**PO Source:** PO 5 — Apply DCD to image REGIONS, not the whole image; treat the spatial map as the output.

**Mechanism:**
The current multi-scale system applies DCD to the full image and to 8 predefined crops, then aggregates 11 scalar scores. Replace the crop strategy with a dense spatial DCD map.

Implementation:

1. Divide the 512x512 image into a 16x16 grid of 32x32 patches (256 patches).
2. For each patch: run a lightweight patch-level PC (depth/normal crop from the full-resolution physics estimator outputs — no re-inference needed, just crop the already-computed maps) and a lightweight patch-level GC (patch encoder with shared weights, same VAE architecture but restricted to 32x32 input).
3. Compute `DCD_map[i,j] = norm_physics_patch[i,j] - norm_generator_patch[i,j]` — a 16x16 spatial score map.
4. The spatial map IS the primary output. The scalar verdict is derived from it via a small CNN head (3 conv layers, global average pool → sigmoid).

Key additions enabled by the spatial map:
- Localized fake regions are detectable even when the majority of the image is real (face-swap case: only the face region is fake, surrounding background is real).
- The spatial map is a human-interpretable artifact: show users WHERE the fakeness signal is concentrated.
- The CNN aggregator learns which spatial patterns (e.g., high DCD in eye regions + low DCD in background) are reliable fake indicators, rather than assuming uniform spatial contribution.

Latency impact: patch-level GC can be highly lightweight (4x4 latent, 1M params) since 32x32 patches contain less structure. Estimated overhead: +30ms for 256 patch GC forward passes in a single batched call. PC patch-level is free — crops from pre-computed maps.

**Why not obviously correct:**
The ADD already has crops (Section 5.3). Using 256 patches instead of 8 crops looks like pure overhead with diminishing returns — "you already have region coverage via crops." The non-obvious gain is that the spatial map creates a STRUCTURED output that a downstream CNN can learn from spatially, rather than treating 8 independent scalars as unstructured features. The CNN aggregator can learn "checkerboard DCD pattern in background = diffusion artifact," which is impossible when crops are processed independently. The spatial map also enables the localization use case that is specifically valuable for face-swaps, which are the hardest failure mode in Phase 1.

---

## B2A5-6 (COLD IDEA 1)
**Name:** Train the PC Reconstructor to FAIL on Real Images (Adversarial Sabotage Training)
**Target ADD Phase:** Phase 1 — Section 2.4 (Physics Reconstructor Training)
**Mechanism:**
Train the physics reconstructor with an adversarial objective: simultaneously minimize reconstruction loss on REAL images AND maximize reconstruction loss on GENERATED images — but use a GAN-style training where the reconstructor sees generated images only through a frozen discriminator signal, never directly. The loss is:

```
L_PC = L_recon(real) - λ * L_recon_proxy(fake)
```

where `L_recon_proxy(fake)` is estimated via a small auxiliary "fakeness predictor" trained in tandem to estimate how well the reconstructor WOULD reconstruct a generated image, without the reconstructor ever seeing generated images directly (contamination prevention). The auxiliary predictor is trained on generated images with a stop-gradient on the reconstructor path.

This creates a reconstructor that is actively tuned to have high loss on generated inputs, not just passively so. The mechanism: the reconstructor learns to exploit physical consistency as a CRUTCH — it over-relies on self-consistent physics cues. Any image where those cues are slightly inconsistent triggers catastrophic reconstruction failure. The physics_loss gap between real and generated images widens because the reconstructor was punished during training for any tendency to "smooth over" physical inconsistencies.

**Why not obviously correct:**
It violates the "NO generated images in PC training" rule from ADD Section 2.4, even if only indirectly via the auxiliary. More critically, adversarial sabotage training can cause the reconstructor to find degenerate solutions — it may learn to intentionally IGNORE some physics features entirely (those that are correlated with generated images) rather than learning to use them correctly. This could make physics_loss higher for real images too if those features were contributing to real reconstruction. The mechanism is valid (this is analogous to adversarial data augmentation in robustness literature), but the risk of degenerate collapse is high enough that it requires careful hyperparameter gating and validation — which is why it was not included in the Phase 1 safe baseline.

---

## B2A5-7 (COLD IDEA 2)
**Name:** DCD Score as KL Divergence Between Compressor Posterior Distributions, Not Point Losses
**Target ADD Phase:** Phase 3 — Section 4.2 (DCD Score Computation)
**Mechanism:**
The current DCD score compares two POINT ESTIMATES (scalar losses). Replace the scalar comparison with a distributional comparison. Both compressors can be made to output distributions:

- PC: Run the physics reconstructor with Monte Carlo dropout (10 forward passes with dropout active at inference). This produces a DISTRIBUTION over reconstructions `{recon_1, ..., recon_10}`, from which you derive a distribution over physics_loss values with mean and variance.
- GC: The VAE already outputs a posterior distribution `q(z|x) = N(μ, σ²)`. The generator_loss distribution is obtained by sampling 10 z values and computing 10 reconstruction MSEs.

DCD score becomes:

```
DCD_distributional = KL(P_physics_loss || P_generator_loss)
```

where both are modeled as Gaussians fitted to the 10-sample loss distributions. For real images: P_physics_loss is a narrow, low-mean distribution (physics is consistent, reconstructor is confident); P_generator_loss is a wide, high-mean distribution (VAE is uncertain about real images). KL is high in one direction and low in the other — the asymmetric KL captures the directional separation. For generated images: the relationship inverts.

Additionally, the VARIANCE of each loss distribution becomes a secondary detection feature: generated images produce HIGH variance in physics_loss (different dropout masks expose different physical inconsistencies) and LOW variance in generator_loss (the VAE is consistently good at encoding fake images regardless of sampling path).

**Why not obviously correct:**
10x inference passes per compressor increases latency from ~215ms to ~1500ms — a 7x cost increase that breaks the latency budget entirely. The obvious reaction is "this is a research curiosity, not a deployable upgrade." The non-obvious mechanism is that MC dropout at inference is not actually required for the PC — the PBAD gate entropy (already available from the promoted Challenger-2 upgrade) is a proxy for PC reconstruction uncertainty without any additional forward passes. And GC variance is cheap since the VAE samples z multiple times in <5ms additional. A hybrid version using PBAD gate entropy as a proxy for PC distributional uncertainty + 5 GC samples is implementable within a +20ms budget, and the KL framework turns what would otherwise be secondary features (gate entropy, z-sampling variance) into a principled unified score rather than ad hoc auxiliary inputs.
