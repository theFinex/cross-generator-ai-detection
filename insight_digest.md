# DCD Pipeline — Insight Digest
# 4-5 non-obvious findings a researcher would NOT know without running this pipeline
# Date: 2026-06-24

---

## Insight 1: The CUSUM residual in drift monitoring is algebraically tautological unless the reference CDF is frozen at calibration time.

A researcher implementing drift monitoring for a percentile-rank normalizer would naturally write:
`residual = raw_loss - CDF.inverse(PRN(raw_loss))`
This is identically zero by construction: PRN(x) = CDF(x), and CDF.inverse(CDF(x)) = x. The residual is 0 for every image, regardless of drift. The CUSUM detects nothing.

The correct implementation requires maintaining TWO normalizer objects: a frozen calibration-time CDF (never updated) and a live normalizer (used for scoring). The residual is `raw_loss - frozen_CDF.inverse(live_PRN(raw_loss))`. Under no drift these are equal. Under drift, the live distribution has shifted while the frozen reference has not — the residual becomes systematically non-zero.

This error appears natural to make (why store a redundant frozen copy?), is not caught by unit tests (residual is always 0 and no assertion fails), and silently disables a critical monitoring capability. A researcher would only discover it by tracing the algebra, not by observing incorrect behavior.

---

## Insight 2: The JPEG ghost curve analogy breaks completely for GC latent dimensions — but the failure reveals something about the nature of generative model compression.

The DCD Ghost Curve (UP-15) attempted to borrow the JPEG ghost detection insight: re-encode at multiple quality levels; native quality produces an interior minimum. The candidate proposed running 4 GC VAEs at {64, 128, 256, 512} latent dims and detecting an interior minimum in the loss curve.

Simulation revealed the analogy is fundamentally invalid. In JPEG ghost detection, the interior minimum occurs because re-encoding at a different quality level introduces NEW artifacts on top of existing ones — the compression history creates an artifact pattern that destructs at the native quality. For GC latent dimensions, there is no re-encoding artifact: additional dimensions always improve reconstruction (more capacity = strictly lower reconstruction loss). The curve is monotonically decreasing for BOTH real and fake images.

The deeper insight: what makes JPEG ghost work is not "native compression level" but "artifact accumulation from repeated re-encoding." GC latent dimensions have no analog because each VAE is trained fresh. A working analog would require SEQUENTIAL compression: compress with 64-dim GC, then try to re-compress the reconstruction with 128-dim GC — the reconstruction's artifacts might create an interior minimum. This is a fundamentally different experimental design that was not proposed.

---

## Insight 3: The ISP noise channel closes the render blind spot not because renders lack noise, but because the noise they do have (when any) lacks temporal and spatial correlation structure from physical sensor readout.

The naive argument for ISP noise detection is "renders have no noise, real cameras do." This is approximately true but understates the signal. The actual mechanism is more precise: real CMOS sensors produce colored (pink) noise due to readout circuitry correlation — noise power is higher at low spatial frequencies (1/f profile). Neural generators produce approximately white (uncorrelated) noise when noise is present. Physically-based renders produce zero noise by default, or fractal/Perlin noise when film grain is added in post.

The critical boundary condition: modern neural ISP pipelines (Google HDR+, Apple Deep Fusion) aggressively suppress sensor noise and may produce a noise floor that looks more like white noise. This means high-end computational photography phones may produce images that the ISP channel scores as "render-like." This is not a bug — it is factually correct that these images have had their camera-provenance signature processed away. The ISP channel is detecting "evidence of physical sensor" not "evidence of a camera existing."

This has a practical implication for forensics: the ISP noise channel cannot prove an image came from a specific camera, only that it retains evidence of uncorrupted sensor noise. Images that have been heavily post-processed (not just AI-generated ones) may score as render-suspicious.

---

## Insight 4: Contrastive training of frozen physics estimators introduces discriminative shortcuts that are invisible to the standard accept-gate (mean real-image loss unchanged) but detectable by a domain-specific benchmark.

UP-7 proposed contrastive fine-tuning of the final 2 layers of MiDaS, Omnidata, and DPT-Illumination on 50K real + 50K fake pairs with a ranking loss. The accept-gate checked that mean physics_loss on real images does not increase.

The simulation identified a failure mode that the accept-gate cannot catch: the estimator heads may learn to fire based on JPEG artifact patterns in the fake training images (which were re-compressed at various quality levels) rather than genuine physics inconsistency. Mean physics_loss on FFHQ real images would be unchanged (FFHQ lacks JPEG artifacts), but the head has learned to discriminate based on compression history rather than physics geometry.

This shortcut would be invisible in the accept-gate but detectable by running the fine-tuned estimators on a standard depth estimation benchmark (NYU Depth v2). If depth estimation accuracy on real scenes drops, the shortcut is occurring — the head has sacrificed physical accuracy for detection discrimination. This test takes ~30 minutes and costs nothing once set up, but it was not specified in the original mechanism.

The general principle: when fine-tuning physics models for detection tasks, always validate on the original physics task. The detection accept-gate catches catastrophic failure but not subtle shortcut learning.

---

## Insight 5: The gating formula for content-conditioned aggregation (UP-16) contains a scale-reduction bug that inverts its key guarantee — and the bug is masked by the correct intuition behind the design.

UP-16 proposed: `DCD_gated = w_physics * norm_physics - (1-w_physics) * norm_generator`

The stated guarantee: "when classifier is uncertain (w_physics = 0.5), reduces exactly to current flat subtraction (monotone improvement)."

The simulation traced: at w_physics = 0.5, DCD_gated = 0.5 * norm_physics - 0.5 * norm_generator = 0.5 * (norm_physics - norm_generator) = 0.5 * DCD_score. This is HALF the DCD_score magnitude, not an equivalent. The guarantee is false.

What is worse: the bias is systematic and hardest on ambiguous images (where the classifier is uncertain). Precisely the images where calibration improvement is most needed are scaled DOWN by 0.5. This means UP-16 as specified would reduce detection confidence on the images that need it most — the opposite of the intended effect.

The correct formulation is either: (a) use w_physics as a weight on the difference `DCD_gated = w_physics * (norm_physics - norm_generator)` with w_physics > 0 always, or (b) use independent weights that sum to 2 at uniform: `DCD_gated = w_p * norm_physics - w_g * norm_generator` where w_p + w_g = 2.0 at w_p = w_g = 1.0. The per-regime PRN CDFs (the valuable part of UP-16) are decoupled from this formula and remain worth implementing as a standalone upgrade.

This type of bug — mathematically incorrect formula that contradicts a stated guarantee — is especially hard to catch because the design intuition is correct (regime-conditioned calibration should help), and the formula looks reasonable at a glance.

