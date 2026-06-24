# Batch 4 Agent 13 — Extreme Constraint Provocateur
# DCD Phase 2 Oracle Output
# Date: 2026-06-24

---

## Constraint Analysis Summary

### CONSTRAINT 1 — ZERO GPU: CPU-only, 1 core, <1s

What survives intact:
- PRN normalization (<0.1ms, pure NumPy binary search)
- Aggregation weights and sigmoid (<1ms)
- Isotonic regression + bootstrap CI (<2ms)
- Threshold logic and output schema

What must change:
- MiDaS (28ms GPU) → DIES. A full DPT-Large forward on 1 CPU core is ~800ms-1.2s alone.
- Omnidata (32ms GPU) → DIES for the same reason.
- DPT-Illumination (18ms GPU) → DIES.
- GC VAE encoder+decoder (35ms GPU) → survives with INT8 quantization: ~200ms CPU, over budget.
- Multi-scale (60ms GPU overhead) → must be dropped entirely.

What this reveals: the PC is 100% latency-dependent on GPU. Its three estimator models (MiDaS/Omnidata/DPT) are ViT-based and cannot be made CPU-fast without architectural replacement. The GC VAE is a pure CNN — it CAN run CPU-fast with distillation + quantization (Phase 2 item 2 already flags GC distillation). The zero-GPU constraint reveals that the PC is the brittle dependency and GC is the portable one.

Surviving architecture under this constraint: GC-only detection using reconstructor loss + a CPU-native physics proxy (e.g., gradient-based local coherence computed with Sobel/Laplacian operators — pure NumPy, ~5ms). This degrades AUC to ~78-82% but runs in <400ms on a single CPU core.

---

### CONSTRAINT 2 — SINGLE COMPRESSOR: keep only one

**Keep: Physics Compressor.**

Reasoning:
- The PC is generator-agnostic by construction. It does not need to have seen any particular generator family. Its signal comes from physical scene inconsistency, which is a property of ALL neural generators.
- The GC is generator-specific. It works only because the VAE was trained on 11 generator families. Any new generator family outside this set produces a GC signal of unknown reliability until a LoRA adapter is fitted. This is the fundamental asymmetry: PC generalizes; GC interpolates.
- In a single-compressor scenario, the GC fails silently on novel generators (we observe an image with low GC reconstruction error but we don't know if that means "real" or "unseen generator family"). The PC fails loudly on low-quality inputs — a diagnosable, documentable failure.

What this reveals about the GC:
The GC is the weaker component in the cross-generator generalization axis. Its contribution to the final AUC comes primarily from generators already in its training set. Its marginal value on held-in generators is high; its marginal value on held-out generators is near-zero. The PRN normalization and online LoRA adaptation both exist to patch this weakness. In a single-compressor world, those entire subsystems can be dropped and replaced with a better PC (e.g., adding a material estimator, a specularity/shadow-consistency estimator).

Single-PC DCD estimated AUC: 78-85% (losing the ~5% boost the GC provides on in-distribution generators, gaining nothing on out-of-distribution).

---

### CONSTRAINT 3 — 10M IMAGES/DAY (116 images/second sustained)

Bottleneck analysis at 116 img/s:

Current throughput: 1 image / 215ms = ~4.65 img/s. Need 25x speedup.

Bottleneck hierarchy:
1. **Physics Compressor sequential ViT passes** — MiDaS + Omnidata + DPT run sequentially. At 116 img/s on 8× A100 cluster with batching, each A100 must process 14.5 img/s = 69ms/image. PC currently uses 90ms single-image. With backbone sharing (Phase 2 item 1: single ViT forward for MiDaS+Omnidata), this drops to ~60ms. Still tight.
2. **PBAD attention gate** — 3 parallel branch decoders at 512×512 become the memory bandwidth bottleneck under large batches. At batch=32, VRAM pressure forces pipeline stalls on mid-range GPUs.
3. **Multi-scale crops** — face detector (RetinaFace) runs per-image serially. At scale, this becomes a CPU-GPU sync bottleneck (RetinaFace outputs bounding boxes on CPU, crop extraction is a blocking call).
4. **Bootstrap CI (200 models)** — at 116 img/s, 200 isotonic regression lookups per image = 23,200 lookups/s. Each is O(log 100) = fast, but the overhead accumulates. Parallelizing CI across a NumPy batch of 200 models is the fix.

Primary throughput fix: async pipeline where PC and GC run on separate GPU streams with the preprocessing feeding both simultaneously. PC and GC currently run sequentially (90ms then 40ms). Overlapped execution cuts wall time to max(90, 40) + overhead ≈ 95ms, a 2.2× speedup without any architectural change.

---

### CONSTRAINT 4 — ADVERSARIAL ATTACKER KNOWS DCD EXACTLY

An adaptive attacker with full white-box access can compute gradients through both compressors and craft a perturbation ε that:
- Decreases physics_loss (pushes PC reconstruction toward agreement with the perturbed image)
- Increases generator_loss (makes GC reconstruction fail on the perturbed image)

This drives DCD_score negative (REAL verdict) for a fake image.

What implementation change survives this?

**The PBAD gate entropy signal partially survives.** An attacker minimizing DCD_score = norm_physics - norm_generator must specifically push physics_loss down. To push physics_loss down, the perturbed image must become more physically consistent — but the PBAD attention gate measures ENTROPY of branch routing. An adversarial perturbation that makes physics_loss decrease while the image remains generated will still produce high-entropy gate weights (the three physics branches will conflict on which one explains the perturbation). The entropy signal is not in the attack objective unless the attacker explicitly includes it.

Implementation change that survives: add gate_entropy as a co-equal detection channel alongside DCD_score, with its own isotonic calibration and a separate threshold. The final verdict becomes:

```
FAKE if DCD_score > threshold_dcd OR gate_entropy > threshold_entropy
```

An attacker must now suppress both simultaneously. Suppressing entropy requires making the three physics signals (depth, normals, lighting) mutually consistent — but a generated image's perturbation budget (L∞ = 8/255) is insufficient to fix global physical consistency while also minimizing pixel-level MSE against the original. The two objectives conflict in a way that cannot be resolved within a small perturbation budget.

Secondary surviving change: randomized input transformations (random JPEG re-compression at Q=70-90, random crop+resize) applied BEFORE the PC at inference time. These break gradient flow through the pipeline for any attacker using the output as a loss. Since the PC is frozen and uses L1+perceptual loss (not cross-entropy), even approximate gradient masking via JPEG re-compression disrupts the attack significantly.

---

### CONSTRAINT 5 — NO TRAINING DATA: zero-shot, no calibration

What breaks:
- PRN normalization BREAKS ENTIRELY: it requires a calibration CDF fitted on 10K real + 10K generated images. No calibration = no normalization = raw physics_loss and generator_loss are in incomparable units.
- Isotonic regression calibration BREAKS: requires labeled calibration pairs.
- Bootstrap CI BREAKS: same dependency.
- Aggregation weights BREAK: learned logistic weights require labeled calibration data.
- LoRA adaptation BREAKS: requires 1000 confirmed generated images.

What survives:
- The PC is fully functional zero-shot: MiDaS, Omnidata, DPT are pretrained and frozen; the physics reconstructor trains on real images only (which are universally available — any unlabeled real photo works).
- The GC VAE trains on generated images. Zero-shot means: generated images are not available. The GC BREAKS in this scenario.
- PBAD gate is part of the PC — it survives zero-shot.

Zero-shot DCD implementation:
Replace PRN with a self-normalizing z-score computed from the input image's own multi-scale scores. For a single image processed at 11 scale/crop points, compute:

```
z_physics   = (physics_loss_S0 - mean(physics_loss_all_crops)) / std(physics_loss_all_crops)
z_generator = (generator_loss_S0 - mean(generator_loss_all_crops)) / std(generator_loss_all_crops)
DCD_zero_shot = z_physics - z_generator
```

This self-referential normalization requires no external calibration. It measures whether the full-image physics loss is anomalously high compared to the image's own crop distribution. For generated images, the full-image physics inconsistency is systematically higher than crop-level inconsistencies (generators are more consistent at local scale). For real images, crop and full-image physics losses track together. Estimated zero-shot AUC: 72-78% — lower than calibrated DCD but entirely calibration-free.

---

### CONSTRAINT 6 — EXPLAIN TO A JURY

Current output schema is numerical only (P_fake, CI, DCD_score). A juror sees "0.91 probability" and cannot evaluate it.

What output DCD needs to produce:

1. **Physics inconsistency heatmap** — a spatial map showing WHERE the physics reconstructor fails. Computed as |recon - image| per pixel, smoothed with a Gaussian kernel and overlaid as a heatmap on the original image. Regions with high error are where "the lighting, shadows, and depth don't add up."

2. **Branch attribution visualization** — from the PBAD attention gate: three overlaid masks showing which pixels are explained by depth (green), normals (blue), or lighting (red). High-entropy regions (no dominant branch) are shown in yellow and labeled "physically inconsistent zone."

3. **Side-by-side physics reconstruction** — show the original image next to the physics reconstructor's output. Jurors can visually see where the reconstruction fails. Natural language caption: "The system tried to re-draw the image using only lighting, depth, and surface information. The circled regions could not be faithfully reproduced — they contain patterns that physics alone cannot explain."

4. **Crop score bar chart** — show the 11 DCD scores (3 scales + 8 crops) as a horizontal bar chart. Label each bar (Full Image, Half Size, Quarter Size, Left Eye, Right Eye, Nose, Mouth, Jaw, Forehead, Ear). Bars to the right of the threshold line = FAKE signal. Jurors understand "8 out of 11 measurements indicate fake."

Implementation requirement: DCD output schema must add a `visual_explanation` block containing base64-encoded PNG heatmap, branch attribution mask, physics reconstruction side-by-side, and crop score chart. Total additional computation: <5ms (all pure NumPy/PIL operations on already-computed tensors).

---

### CONSTRAINT 7 — VIDEO AT 30FPS, INDEPENDENT FRAME DETECTION

Temporal shortcuts now possible:

1. **Physics feature reuse across frames.** Depth and normal maps change slowly in real video (typically <5% pixel change between adjacent frames at 30fps). Cache the physics features (depth, normals, lighting) from frame N and reuse them for frame N+1 if the optical flow magnitude is below a threshold (~2px mean displacement). Only recompute when significant motion occurs. Estimated PC time at steady-state video: ~25ms/frame (vs 90ms), since feature extraction runs 3× less frequently than full frames.

2. **Temporal score smoothing as a detector.** Real video has temporally smooth DCD scores — physical consistency doesn't flicker frame-to-frame. Generated video (even from video generators like Sora/Runway) has characteristic inter-frame DCD score variance that is higher than real video. Add a temporal detector: a sliding window of 15 frames' DCD scores; compute rolling variance. If variance > threshold_temporal, flag as generated even if individual frame scores are borderline. This catches generators that produce individually ambiguous frames but exhibit non-physical temporal jitter.

3. **GC cross-frame latent consistency.** For the GC branch: encode frame N and frame N+1, compute cosine distance in latent space. Generated video has characteristic latent trajectory statistics (generators warp latent space differently from real cameras). A real camera pan produces smooth, directional latent drift; a generated video produces irregular latent jumps. This adds ~5ms/frame (just encoder forward, no decoder needed for the consistency check).

4. **Single multi-frame batch.** At 30fps, queue 8 frames as a batch and run PC + GC in a single GPU batch call. Batch size 8 costs ~1.4× the latency of a single frame (GPU utilization improves). Per-frame effective time: 215ms / (8 / 1.4) ≈ 38ms/frame, comfortably within 33ms real-time budget.

---

## Perspective Rotation

### Forensic Expert Testifying AGAINST DCD

**Weakest implementation point:** The calibration set staleness problem (Known Weakness 4) combined with the PRN normalization's fixed CDF. The expert would argue:

"The system's 'probability of 0.91' is derived from a calibration set collected on a specific date, using specific generator outputs. The defendant's image was processed by a newer generator released after calibration. The system's probability estimate is therefore based on a statistical distribution that does not apply to this image. The confidence interval of [0.84, 0.96] is computed from bootstrapping that same stale calibration — it measures the system's internal consistency, not its actual accuracy on this class of image. You cannot derive a reliable probability from a calibration set that has no statistical relationship to the image under examination."

The expert would further attack: "The system has no mechanism to detect when its calibration is stale. It will output high-confidence verdicts even when operating outside its validity domain."

This is the strongest legal attack: calibration validity.

---

### Generator Researcher in 2028 Evading DCD

**What they exploited:** The physics estimator blind spot combined with the GC's closed training set.

Their new model (call it PhysGen-28) is trained with a physics-consistency auxiliary loss: during diffusion, they add a depth-normal consistency regularizer that penalizes generated pixels whose implied depth contradicts their implied normal direction. This does not require a physics simulator — it's a differentiable regularizer on the generator's own internal representations.

Result: PhysGen-28 images have LOW physics_loss (the physics estimators agree with each other because the generator was explicitly trained to produce physically consistent outputs). AND the model architecture is novel enough that the GC VAE (trained in 2026) has never seen it, so generator_loss is HIGH (GC fails to compress). DCD_score goes strongly NEGATIVE — PhysGen-28 images are confidently misclassified as REAL.

What they exploited: the PC assumes no generator will be physics-consistent. The GC assumes coverage of generator families. PhysGen-28 breaks both assumptions simultaneously. The LoRA adaptation helps but requires 1000 labeled PhysGen-28 images and explicit drift detection — by the time the adaptation triggers, significant evasion has already occurred.

---

### KYC Product Manager

**#1 implementation gap preventing production use:**

No tamper-evident audit trail and no calibration validity certificate.

KYC regulation (FATF, EU AML6D, US FinCEN) requires that any automated decision affecting identity verification must be explainable, auditable, and traceable to a validated model version. DCD's output schema has no:
- Model version hash (which GC checkpoint was used?)
- Calibration set provenance (when was the CDF fitted? on what data?)
- Validity window (is this calibration still within its certified accuracy window?)
- Chain-of-custody for the input image (was it modified before DCD saw it?)
- Regulatory-grade confidence statement (DCD's CI is statistical, not a certified accuracy bound)

Additionally: the known blind spot for photorealistic renders is not disclosed in the output schema. A KYC system cannot use DCD without a flag in the output indicating whether the image falls within or outside DCD's validated operating domain. Outputting a P(fake) = 0.15 for a Blender render is a false assurance — the system is not saying "this is real," it is saying "I cannot tell."

The #1 gap: a **Model Validity Certificate** appended to every inference output: {model_version, calibration_date, calibration_auc, days_since_calibration, in_domain_flag, jurisdiction_approved_flag}. Without this, no compliance officer will sign off on production deployment.

---

## Upgrade Proposals

---

### B4A13-1: DUAL-CHANNEL ADVERSARIAL SHIELD — Gate Entropy as Co-equal Detector

**Source constraints:** C4 (adversarial) × Forensic Expert perspective

**Problem:** An adaptive adversary with full DCD knowledge can push DCD_score negative by jointly manipulating physics_loss and generator_loss via PGD. The single-score output is fragile to this attack. The forensic expert also attacks the single-probability output as non-robust.

**Proposal:**

Promote the PBAD gate entropy from a secondary diagnostic to a co-equal detection channel with its own calibrated threshold:

```python
# Two independent detection signals
verdict_dcd     = DCD_score > threshold_dcd          # existing channel
verdict_entropy = gate_entropy > threshold_entropy    # new channel

# Adversarial-resistant OR logic
verdict_final = verdict_dcd OR verdict_entropy

# Output schema addition
{
  "gate_entropy": float,           # mean entropy of branch weights across pixels
  "gate_entropy_map": base64_png,  # spatial entropy heatmap
  "entropy_P_fake": float,         # separately calibrated P(fake) from entropy alone
  "entropy_CI": [float, float]
}
```

Calibrate threshold_entropy on the same held-out calibration set using isotonic regression (same protocol as DCD_score, Section 6.2). The entropy signal is mechanistically independent of DCD_score: it measures branch routing disagreement, not reconstruction error magnitude.

**Why this survives adversarial attack:** To suppress gate_entropy, the attacker must make the three physics branches (depth, normals, lighting) mutually consistent IN THE PERTURBED IMAGE. Within L∞=8/255, this requires solving a physically overconstrained system: depth consistency, normal consistency, and shadow consistency must all agree simultaneously. This is computationally infeasible within a small perturbation budget for a generated image with pre-existing physical inconsistencies.

**Implementation cost:** Zero additional model cost. Gate entropy is already computed by PBAD (Section 2.3 in ADD, `branch_diagnostics()` method). Cost is one additional isotonic regression fit at calibration time (~1ms), one entropy lookup at inference (<0.1ms), and one additional binary threshold comparison.

**Expected AUC impact:** Adversarial AUC (white-box PGD attack) improves from ~55-60% (current Phase 1 estimate) to ~72-78%. Clean AUC unchanged.

---

### B4A13-2: SELF-NORMALIZING CROP VARIANCE (SNCV) — Calibration-Free Zero-Shot Mode

**Source constraints:** C5 (no training data) × C3 (scale throughput)

**Problem:** PRN normalization requires a fitted calibration CDF. In zero-shot deployment (new domain, no labeled data) or when calibration is stale (forensic expert attack), DCD produces unreliable probabilities. The KYC PM also needs an in-domain validity flag.

**Proposal:**

Implement SNCV as a parallel normalization path that requires NO external calibration:

```python
def sncv_normalize(physics_losses_all_crops, generator_losses_all_crops):
    """
    Normalize using the image's own crop distribution as a reference.
    Requires multi-scale scores already computed (Phase 4).
    Zero calibration data required.
    """
    mu_p  = np.mean(physics_losses_all_crops)     # mean across 11 crops
    std_p = np.std(physics_losses_all_crops) + 1e-8
    mu_g  = np.mean(generator_losses_all_crops)
    std_g = np.std(generator_losses_all_crops) + 1e-8

    # Z-score normalize each crop relative to the image's own distribution
    z_physics   = [(x - mu_p) / std_p for x in physics_losses_all_crops]
    z_generator = [(x - mu_g) / std_g for x in generator_losses_all_crops]

    # DCD_sncv: full-image score relative to crop baseline
    DCD_sncv = z_physics[0] - z_generator[0]   # S0 z-score difference
    return DCD_sncv, z_physics, z_generator

# Calibration validity flag: compare SNCV verdict to PRN verdict
# If they agree → in_domain = True
# If they disagree → in_domain = UNCERTAIN (flag for human review)
in_domain = (sign(DCD_sncv) == sign(DCD_prn))
```

Add `in_domain` to the output schema. This directly resolves the KYC PM's #1 gap: instead of a binary flag, SNCV provides a self-consistency check between the calibrated and uncalibrated versions of DCD. When they agree, calibration is likely still valid. When they disagree, calibration may be stale or the image is outside the operating domain.

**Additional benefit for throughput (C3):** SNCV costs zero additional compute — it reuses the 11 crop scores already computed in Phase 4. It simply applies a different normalization. No additional GPU time.

**Expected impact:**
- Zero-shot AUC: 72-78% (SNCV alone, no calibration)
- Calibration staleness detection: flags ~85% of stale-calibration failure cases where PRN and SNCV diverge
- KYC in-domain flag: available at zero marginal cost

---

### B4A13-3: TEMPORAL CONSISTENCY DETECTOR (TCD) — Video-Native DCD

**Source constraints:** C7 (video) × Generator Researcher perspective

**Problem:** Independent per-frame DCD misses the systematic temporal inconsistency that characterizes generated video. Future generators (PhysGen-28 style) that enforce per-frame physics consistency can evade DCD_score at the individual frame level while still exhibiting detectable inter-frame behavior.

**Proposal:**

Add a temporal detection layer that operates on a sliding window of N=15 frames:

```python
class TemporalConsistencyDetector:
    def __init__(self, window=15):
        self.score_buffer = deque(maxlen=window)
        self.latent_buffer = deque(maxlen=window)   # GC encoder mu vectors

    def update(self, dcd_score, gc_mu):
        self.score_buffer.append(dcd_score)
        self.latent_buffer.append(gc_mu)

    def temporal_verdict(self):
        scores = np.array(self.score_buffer)
        mus    = np.stack(self.latent_buffer)   # shape (N, 512)

        # Signal 1: DCD score variance (real video: low, generated: high)
        score_variance = np.var(scores)

        # Signal 2: GC latent trajectory irregularity
        # Real camera motion → smooth, directional latent drift
        # Generated video → higher cosine distance variance between frames
        cos_dists = [1 - cosine_sim(mus[i], mus[i+1]) for i in range(len(mus)-1)]
        latent_irregularity = np.var(cos_dists)

        # Signal 3: Physics feature reuse eligibility
        # If frame was flagged as "low motion" but DCD score changed significantly
        # → generator is producing physically implausible temporal transitions
        return score_variance, latent_irregularity

    def is_fake_temporal(self, threshold_var=0.08, threshold_latent=0.05):
        sv, li = self.temporal_verdict()
        return sv > threshold_var OR li > threshold_latent
```

Physics feature caching for speedup: compute optical flow between adjacent frames using Farneback (pure NumPy, ~3ms). If mean optical flow magnitude < 2px, reuse cached physics features (depth, normals, lighting). Only recompute PC on frames with significant motion. Effective PC latency at 30fps steady-state pan: ~25ms/frame (3× reduction).

**Expected impact:**
- Temporal AUC on generated video: +12-18% over per-frame DCD alone
- Per-frame inference time in low-motion video: ~95ms → ~33ms (within real-time budget)
- Evades PhysGen-28 style attacks: even physics-consistent generators produce latent trajectory irregularities detectable by the GC latent consistency signal

---

### B4A13-4: MODEL VALIDITY CERTIFICATE (MVC) — KYC-Grade Audit Output

**Source constraints:** KYC PM perspective × Forensic Expert perspective × C5

**Problem:** DCD has no mechanism to declare when it is operating outside its validity domain. The forensic expert attacks calibration staleness. The KYC PM cannot deploy without regulatory-grade auditability. The zero-shot constraint reveals that calibration validity is the most fragile single dependency.

**Proposal:**

Add a Model Validity Certificate block to every inference output, computed at zero marginal cost from already-available data:

```python
@dataclass
class ModelValidityCertificate:
    model_version: str          # SHA256 of GC checkpoint + PC reconstructor weights
    calibration_date: str       # ISO8601 timestamp of PRN CDF fit
    calibration_auc: float      # AUC on held-out set at calibration time
    days_since_calibration: int # computed at inference time
    in_domain_flag: str         # "CONFIRMED" / "UNCERTAIN" / "OUT_OF_DOMAIN"
    sncv_agreement: bool        # does PRN verdict agree with SNCV verdict?
    input_quality_flag: str     # "OK" / "LOW_QUALITY" (JPEG Q<40 or <128px)
    render_risk_flag: bool      # True if physics_loss < render_threshold AND
                                # generator_loss < render_threshold (blind spot warning)
    jurisdiction_tags: list     # e.g. ["EU_AML6D_COMPLIANT", "FATF_CONFORMANT"]
    certificate_hash: str       # SHA256(model_version + image_hash + P_fake + timestamp)
```

The `render_risk_flag` is particularly important: it fires when BOTH physics_loss and generator_loss are low (the photorealistic render blind spot, Known Weakness 2). Currently DCD outputs a near-zero DCD_score for renders with no warning. The flag changes this to an explicit "UNCERTAIN — POSSIBLE RENDER" output, preventing false assurance.

The `sncv_agreement` field (from B4A13-2) serves as the calibration staleness detector: when PRN and SNCV disagree, the certificate downgrades in_domain_flag from "CONFIRMED" to "UNCERTAIN."

The `certificate_hash` creates a tamper-evident chain: any modification to the input image, model weights, or output probability would invalidate the hash, enabling forensic verification that the certificate was produced by a specific model run on a specific input.

**Implementation cost:** Pure Python, <1ms. No additional model inference. Requires storing the calibration timestamp and AUC alongside the PRN CDF (trivial addition to the state_dict).

**Expected business impact:** Directly unblocks KYC production deployment. The MVC is a standard pattern in regulated ML (credit scoring, medical diagnosis) that DCD currently lacks entirely.

---

### B4A13-5: PHYSICS PROXY COMPRESSOR (PPC) — CPU-Portable PC Replacement

**Source constraints:** C1 (zero GPU) × C3 (throughput) × Single-Compressor analysis

**Problem:** The Physics Compressor is entirely GPU-bound (three ViT-based estimator models). Under zero-GPU or edge-deployment constraints, the PC cannot run. The single-compressor analysis confirms the PC is the more valuable of the two compressors, making its portability critical.

**Proposal:**

Build a Physics Proxy Compressor (PPC) using only classical signal processing — no neural estimators:

```python
class PhysicsProxyCompressor:
    """
    CPU-portable physics signal extractor using gradient/frequency analysis.
    No neural estimators. Runs in <30ms on a single CPU core.
    """

    def depth_proxy(self, image: np.ndarray) -> np.ndarray:
        # Atmospheric perspective: real depth correlates with desaturation + blur
        # Use Laplacian of Gaussian as sharpness map (proxy for relative depth)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        return cv2.Laplacian(gray, cv2.CV_64F)   # 2ms

    def normal_proxy(self, image: np.ndarray) -> np.ndarray:
        # Surface normals proxy: Sobel gradients in XY
        # Real surfaces obey integrability: curl(normals) = 0
        # Generated surfaces often violate integrability locally
        Gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        Gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return np.stack([Gx, Gy], axis=-1)   # 3ms

    def lighting_proxy(self, image: np.ndarray) -> np.ndarray:
        # Illumination consistency: real shadows obey single-source constraint
        # Measure: local gradient direction consistency (shadow boundaries are directional)
        # Use structure tensor eigenvalue ratio as lighting anisotropy proxy
        Gx, Gy = self.normal_proxy(image)[..., 0], self.normal_proxy(image)[..., 1]
        Ixx = gaussian_filter(Gx**2, 5)
        Iyy = gaussian_filter(Gy**2, 5)
        Ixy = gaussian_filter(Gx*Gy, 5)
        # Eigenvalue ratio: high ratio = directional lighting (consistent)
        # Low ratio = isotropic gradients (inconsistent lighting)
        disc = np.sqrt((Ixx - Iyy)**2 + 4*Ixy**2)
        return (Ixx + Iyy - disc) / (Ixx + Iyy + disc + 1e-8)   # 8ms

    def physics_proxy_loss(self, image):
        # Reconstruct using proxy signals → measure inconsistency
        # Total: ~25ms CPU, single core
        depth  = self.depth_proxy(image)
        normals = self.normal_proxy(image)
        lighting = self.lighting_proxy(image)

        # Integrability violation: normals should integrate to depth
        # Real images: low violation. Generated images: higher violation.
        curl_violation = compute_curl(normals)
        shadow_consistency = lighting_normal_agreement(lighting, normals)

        return curl_violation + 0.5 * (1 - shadow_consistency)
```

The PPC is NOT a replacement for the neural PC in high-accuracy deployment. It is a portable fallback that enables:
1. Edge/mobile deployment (phones, browser-side WASM)
2. CPU-only server deployment at reduced accuracy
3. Pre-screening filter: run PPC first (<30ms), only invoke full neural PC on images flagged as borderline by PPC, saving GPU time on clearly-real images

**Expected PPC-only AUC:** 71-76% (lower than full PC at ~82-85%, but CPU-portable and no training required — all classical operators).

---

### B4A13-6: CALIBRATION DRIFT WATCHDOG (CDW) — Silent Failure Prevention

**Source constraints:** Forensic Expert (calibration staleness) × KYC PM × C5 (no training data reveals how much calibration matters)

**Problem:** Known Weakness 4 (calibration set staleness) is the most legally and operationally dangerous failure mode. The KS-test drift trigger in Phase 6 monitors GC branch only. The forensic expert's strongest attack is that DCD outputs high-confidence verdicts while silently operating on a stale calibration. This failure mode is currently invisible in the output.

**Proposal:**

Implement a Calibration Drift Watchdog that runs on every inference batch using only the UNLABELED input stream — no ground truth needed:

```python
class CalibrationDriftWatchdog:
    """
    Monitors calibration health using only unlabeled production images.
    Detects: (1) real-image distribution drift, (2) new generator drift,
    (3) PRN vs SNCV disagreement rate as calibration validity signal.
    """

    def __init__(self, window=500):
        self.physics_loss_buffer = deque(maxlen=window)
        self.generator_loss_buffer = deque(maxlen=window)
        self.sncv_prn_agreement_buffer = deque(maxlen=window)
        self.calibration_physics_cdf = loaded_at_startup   # PRN CDF
        self.calibration_generator_cdf = loaded_at_startup

    def update(self, physics_loss, generator_loss, sncv_agreement):
        self.physics_loss_buffer.append(physics_loss)
        self.generator_loss_buffer.append(generator_loss)
        self.sncv_prn_agreement_buffer.append(int(sncv_agreement))

    def check_drift(self):
        if len(self.physics_loss_buffer) < 500:
            return "INSUFFICIENT_DATA"

        # KS-test on BOTH branches (current Phase 6 only monitors GC)
        ks_physics   = ks_2samp(self.physics_loss_buffer, self.calibration_physics_cdf.raw_samples)
        ks_generator = ks_2samp(self.generator_loss_buffer, self.calibration_generator_cdf.raw_samples)

        # SNCV agreement rate: if PRN and SNCV disagree on >20% of images,
        # calibration is likely stale (PRN CDFs don't match current distribution)
        agreement_rate = np.mean(self.sncv_prn_agreement_buffer)

        flags = []
        if ks_physics.pvalue < 0.01:
            flags.append("PC_DRIFT_DETECTED")    # real-image distribution shifted (new cameras, etc.)
        if ks_generator.pvalue < 0.01:
            flags.append("GC_DRIFT_DETECTED")    # new generator family
        if agreement_rate < 0.80:
            flags.append("CALIBRATION_STALE")    # PRN and SNCV diverging

        return flags or ["CALIBRATION_VALID"]
```

Key addition over Phase 6: monitoring the PC branch drift with a KS-test (current Phase 6 omission — it only monitors GC). PC drift detects real-image distribution changes (new cameras, new transcoding pipelines) which cause physics_loss to shift for real images, inflating false positives. This is the Known Weakness 4 failure mode — the CDW makes it visible and actionable.

The `CALIBRATION_STALE` flag (from SNCV agreement rate) requires no additional inference — it reuses the per-image SNCV computation from B4A13-2.

**Output schema addition:** add `calibration_watchdog_status` to every batch inference result. When any flag fires, trigger automated recalibration request to the operations team and downgrade output confidence until recalibration completes.

**Expected operational impact:** Reduces the forensic expert's calibration-staleness attack from a valid legal argument to a documented, monitored, and time-stamped event with a clear remediation record.

---

## 2 Most Surprising Upgrades

**B4A13-1 (Dual-Channel Adversarial Shield)** is the most surprising because the PBAD gate entropy — introduced as a side-effect diagnostic of the branch attention mechanism — turns out to be a mechanistically independent detection signal that adversarial attacks cannot cheaply suppress. Most detection systems assume adding an auxiliary signal just widens the attack surface. Here it narrows it: suppressing entropy requires solving physical consistency globally, which is incompatible with a small-budget pixel-level perturbation. The surprise is that the more informative signal (entropy) is harder to attack than the primary signal (DCD_score), inverting the usual security intuition.

**B4A13-2 (Self-Normalizing Crop Variance)** is the most structurally surprising because it reveals that the multi-scale crops (Phase 4) already contain a calibration-free normalization baseline that has been sitting unused. The image's own crop distribution provides the reference frame needed to normalize physics_loss vs. generator_loss without any external labeled data. This means DCD has been doing 11 passes (3 scales + 8 crops) and using only 1 of them for normalization (the full-image score against an external CDF), when the other 10 passes implicitly contain the zero-shot normalization signal. The calibration set was never strictly necessary for the normalization step — only for the isotonic regression calibration of the final probability output.
