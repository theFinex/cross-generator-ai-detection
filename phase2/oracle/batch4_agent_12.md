# Batch 4 Agent 12 — Biomimicry Naturalist Oracle
# IDs: B4A12-1 through B4A12-5
# Date: 2026-06-24

---

## ABSTRACTION MAP (Biological → DCD Terms)

| DCD Concept | Biological Translation |
|---|---|
| Physics Compressor | Sensory system tuned to physical causation — photoreceptors calibrated to natural light statistics |
| Generator Compressor | Pattern recognizer for synthetic/manufactured origin — urban-environment detector in migratory birds |
| DCD score | Discrimination signal: "this stimulus fits local-causal reality vs. global-assembled artifact" |
| Generator VAE drift | Pathogen mutation / novel toxin — immune system faces an antigen it has never catalogued |
| PRN normalization | Cross-modal gain control — equalize two differently-scaled sensory channels before comparison |
| PBAD branch routing | Multi-receptor convergence with winner-routing — opponent-process color vision |
| Multi-scale aggregation | Foveal + peripheral integration — primate visual hierarchy |
| Online adaptation (LoRA) | Somatic hypermutation — adaptive immune response to novel antigen without destroying memory B-cells |

---

## FIVE KINGDOMS SEARCH

### B4A12-1 — Bacteria: Quorum-Sensing Threshold with Cheater Detection

**Mechanism:** Vibrio fischeri bacteria emit autoinducer molecules continuously. Each cell also samples the ambient autoinducer concentration. The cell fires bioluminescence ONLY when ambient concentration exceeds a threshold — meaning the population density is genuine (many real cells nearby). Selection pressure: "cheater" cells that fire without sufficient real neighbors waste energy and die out. The system evolved to distinguish authentic population signal from spurious diffusion artifacts.

**Abstract transfer:** Distinguish a signal that is consistent at multiple independent sampling points (real, locally-caused) from a signal that appears coherent at one point but does not replicate across independent probes (synthetic, globally assembled).

**Map to DCD:** Phase 4 Multi-Scale Aggregation + Phase 5 Calibration.

**Implementation change:** Replace the current learned linear weight aggregation (`sigmoid(w @ scores + bias)`) with a quorum gate: require that a FAKE verdict from the final_score is corroborated by at least K of the 11 individual DCD scale/crop scores independently exceeding threshold (K configurable, default K=6). If fewer than K individual scores agree, output a UNCERTAIN band rather than forcing a binary verdict. This prevents a single outlier crop or scale from swinging the final score; real images that happen to have one anomalous crop region still fail the quorum. Report `quorum_k` in the output schema.

**Expected improvement:** Reduces false positives on real images with locally unusual regions (specular highlights, motion blur patches). Estimated FPR reduction at fixed 90% TPR: 3-6%.

---

### B4A12-2 — Fungi: Mycelial Inconsistency Detection (Anastomosis Self/Non-Self Gate)

**Mechanism:** When two fungal hyphae approach each other, they fuse (anastomosis) ONLY if they share the same vegetative compatibility group (VCG). Non-self hyphae trigger a programmed death response at the contact point. The VCG check is a local pairwise consistency test — not a global recognition of the whole organism, just a point-to-point signal compatibility assay. A single incompatible junction anywhere triggers rejection.

**Abstract transfer:** Run pairwise consistency checks between independently derived descriptors at local junctions. If any local pair is mutually incompatible, flag the whole as non-self (artificial).

**Map to DCD:** Phase 2 Physics Compressor, specifically the PBAD reconstructor's branch routing.

**Implementation change (B4A12-2):** Add a pairwise consistency loss to the PBAD physics reconstructor training. Beyond the current L1 + perceptual loss on the final reconstruction, add a cross-branch consistency term:

```
L_cross = mean(|depth_rgb - normals_rgb|) + mean(|normals_rgb - light_rgb|) + mean(|depth_rgb - light_rgb|)
L_total = L_recon + 0.1 * L_perceptual + λ_cross * L_cross
λ_cross = 0.05
```

During training on real images, this penalizes branch decoders that disagree with each other — forcing depth, normals, and lighting branches to converge to a self-consistent physical explanation. At inference on generated images, the branches will be forced to express their internal disagreement as explicit loss rather than averaging it away. This augments the existing `gate_entropy` secondary signal with a direct cross-branch penalty that propagates into `physics_loss`.

**Expected improvement:** physics_loss gap (fake - real) increase of additional +0.010 to +0.020 absolute on top of the PBAD baseline. Equivalent to exposing "junction incompatibilities" that the attention gate alone could mask.

---

### B4A12-3 — Plants: Herbivore Damage vs. Mechanical Damage Discrimination (Wound Signal Specificity)

**Mechanism:** When a caterpillar bites a leaf, plants release jasmonic acid (JA) systemically. When the same damage is inflicted mechanically (scissors), JA response is significantly weaker. The discriminator is not the physical geometry of the wound — it is the presence of herbivore-specific molecular signatures (regurgitant enzymes, fatty acid conjugates). The plant has a two-channel system: Channel 1 detects physical disruption (geometry, pressure), Channel 2 detects biochemical markers of biological agency. Agreement between channels upgrades the threat response; Channel 1 alone does not trigger full defense.

**Abstract transfer (critical):** A real image carries TWO types of consistent evidence — physical geometry consistency (depth/normals/lighting agree) AND statistical texture signatures characteristic of real sensor physics (Poisson shot noise, Bayer demosaic artifacts, optical aberration at edges). A generated image may pass Channel 1 (physically plausible geometry) but fail Channel 2 (lacks authentic sensor noise signatures). This is the structural blind spot for photorealistic renders — they pass geometry but fail sensor.

**Map to DCD:** Phase 2 Physics Compressor — the KNOWN WEAKNESS: Blender/Unreal renders score near-zero because their geometry is physically self-consistent. This is the wound-without-herbivore case: physical disruption without biological agency signal.

**Implementation change (B4A12-3 — HIGH VALUE):** Add a third compressor branch: Sensor Physics Compressor (SPC). The SPC does NOT use depth/normals/lighting. Instead it models camera sensor statistics:

- Noise model: estimate local shot noise variance per-pixel (real cameras follow Poisson + read noise; neural generators and renderers produce spatially smooth noise or none)
- Demosaic signature: real JPEGs from cameras carry characteristic color fringing patterns at high-frequency edges from the Bayer demosaic step; renderers and neural generators do not
- Lens aberration map: real lenses produce consistent radial chromatic aberration and vignetting; generators produce flat, uniform color across the frame edge

Implement as a lightweight CNN (3M params) trained to reconstruct the noise residual of real photographs after subtracting a denoised version (DnCNN-style). For real images, this residual is structured (follows sensor physics). For neural-generated and physically-rendered images, the residual is unstructured or absent.

```
sensor_loss = L1(noise_residual_predicted, noise_residual_actual)
```

Add `sensor_loss` as a fourth term in the DCD score alongside `physics_loss`:
```
DCD_extended = norm_physics - norm_generator + α * norm_sensor
α = 0.5 (tuned on calibration set)
```

This directly addresses Limitation 2 (photorealistic renders): renders fail the sensor channel even when they pass the geometry channel. The "two-channel agreement upgrade" means a render that passes geometry but fails sensor still gets a positive (FAKE) DCD component.

**Expected improvement:** Estimated +15-25% AUC recovery on photorealistic renders (currently near-random). On standard neural generators: minimal change (they already fail geometry). This closes the most significant structural blind spot in Phase 1.

---

### B4A12-4 — Invertebrates: Honeybee Real vs. Artificial Flower Discrimination (Multi-Modal Congruence Test)

**Mechanism:** Honeybees can distinguish real flowers from artificial ones even when the artificial flower matches the visual appearance perfectly. The discrimination cue is multi-modal congruence: real flowers carry UV reflection patterns, electrostatic charges, thermal signatures, and volatile scent — all simultaneously and in a consistent spatial arrangement. Artificial flowers may match one or two cues but almost never all five simultaneously in the correct geometric relationship. The bee's brain computes not just the presence of each signal but whether their spatial distributions are mutually consistent (the UV pattern should align with the scent gradient, the electrostatic field should follow the petal geometry, etc.).

**Abstract transfer:** Real images have multiple independent information channels that are geometrically consistent with each other because they share a single physical cause. Generated images are assembled from learned correlations that hold statistically but not at the precise spatial registration level.

**Map to DCD:** Phase 4 Multi-Scale Extension, specifically the crop-level score aggregation.

**Implementation change (B4A12-4):** Add a spatial registration consistency check between PC branch outputs. Currently the 11 DCD scores (3 scales + 8 crops) are aggregated by a flat linear weighting. Upgrade to a spatial congruence scorer: for face images, check whether the depth-estimated 3D face geometry is spatially congruent with the lighting-estimated illumination direction.

Specifically: extract the dominant illumination direction from DPT-Illumination output (a 2D vector in image space). Extract the surface normal map from Omnidata. Compute the expected highlight/shadow pattern for that illumination + normal combination (Lambertian rendering). Compare against actual image luminance distribution using SSIM. Call this `congruence_score`.

```
congruence_loss = 1.0 - SSIM(predicted_shading, actual_luminance_channel)
```

Add `congruence_loss` as an auxiliary input to the Phase 4 aggregation logistic regression (12 inputs become 13). This catches the class of generated images where depth, normals, and lighting each look plausible in isolation but are not spatially registered — the bee detecting UV-scent misalignment.

**Expected improvement:** AUC +0.02 to +0.04 specifically on the subset of generated images that fool the single-channel physics loss. Gate entropy from PBAD already partially captures this, but the explicit spatial congruence score provides a direct, differentiable signal.

---

### B4A12-5 — Vertebrates: Predator Recognition via Invariant Feature Extraction (Immune + Visual Combined)

**Mechanism:** Vertebrate adaptive immune systems use a two-stage recognition architecture. Stage 1 (innate): pattern recognition receptors (PRRs) detect pathogen-associated molecular patterns (PAMPs) — conserved structural features present in all bacteria, fungi, viruses (e.g., LPS, flagellin, dsRNA). These are invariant features that evolution could not easily discard because they are structurally essential to the pathogen. Stage 2 (adaptive): somatic hypermutation generates antibody diversity to recognize novel antigens. Critically, Stage 1 cannot be fooled by mutation because PAMPs are functionally conserved — a bacterium that loses LPS dies.

**Abstract transfer (maps directly to DCD's core theory):** The Physics Compressor IS the innate immune system. Physical laws (depth-normal-lighting consistency) are PAMPs — structurally essential features of real photographs that cannot be removed without destroying the image. The Generator Compressor IS the adaptive immune system — trained on known generators, adaptable via LoRA to new ones. The key insight: the innate branch should be IMPOSSIBLE to fool by optimization because the target features are structurally necessary.

**Map to DCD:** Phase 6 Online Adaptation — specifically the known weakness that the KS-test trigger monitors only the GC branch, missing PC branch drift.

**Implementation change (B4A12-5):** Add a PC branch health monitor running in parallel with the existing KS-test on GC. The PC branch, being frozen, should produce a stable physics_loss distribution on real images over time. If real images are showing increased physics_loss (sensor/camera/resolution drift), the normalization calibration is stale but no alarm fires. Implement:

```python
# Separate rolling window for PC branch — real images only
# Use a subset of incoming images labeled REAL by high-confidence verdicts (P_fake < 0.1)
ks_stat_pc, ks_p_pc = ks_2samp(
    physics_losses_window_real,   # last 200 real-labeled images
    physics_losses_calibration    # stored at calibration time
)

if ks_p_pc < 0.05:
    trigger_recalibration_alert("PC_branch_drift")
    # Do NOT retrain PC (it is frozen)
    # DO refit PRN CDFs on a fresh calibration sample
    # DO refit isotonic regression
```

This closes Limitation 4 (calibration set staleness) for the PC branch. The existing KS-test on GC catches generator drift. Adding the PC-branch monitor creates bilateral surveillance — the innate system monitors itself just as the vertebrate innate system has complement-system self-regulation. Estimated cost: negligible (statistical test on an existing rolling buffer).

**Expected improvement:** Silent score collapse events (Limitation 4) reduced. Calibration freshness maintained without manual intervention. No AUC gain directly, but prevents degradation over time — estimated 2-5% AUC preservation per 3-month deployment window on distribution-drifting deployments.

---

## TOP 3 TRANSFER RANKING

### RANK 1 — B4A12-3 (Plant: Sensor Physics Compressor)
**Most powerful.** Directly closes Limitation 2 (photorealistic renders — currently near-random detection). Adds an entirely new information channel (sensor physics) that physical renderers cannot fake without simulating camera hardware. The "two-channel agreement" structure maps exactly onto the plant's dual wound/herbivore channel. Implementation is self-contained and does not alter existing PC or GC branches.

### RANK 2 — B4A12-2 (Fungi: Cross-Branch Consistency Loss)
**Highest leverage per implementation cost.** A two-line addition to the PBAD training loss. Forces the three physics branch decoders to be mutually consistent on real images, which directly amplifies the physics_loss gap on generated images. No inference overhead. Synergizes with existing PBAD architecture.

### RANK 3 — B4A12-5 (Vertebrate: PC Branch Health Monitor)
**Best risk-mitigation per cost.** Closes the unmonitored blind spot in the KS-test drift detection system. No model changes, no training, no latency — pure statistical monitoring on an existing buffer. Prevents silent calibration collapse in production deployment.

---

## MOST POWERFUL SINGLE BIOLOGICAL TRANSFER

**B4A12-3: Sensor Physics Compressor (Plant Dual-Channel Wound Discrimination)**

The plant's insight is architectural: no single channel is sufficient — you need a second channel that is mechanistically independent of the first. DCD Phase 1 has one physics channel (geometry) and one generator channel. Photorealistic renders defeat the geometry channel entirely. The sensor physics channel cannot be defeated by renders or by neural generators because it targets what the camera hardware physically imprints on the image — a signal that neither class of "fake" image possesses. This is not an incremental improvement; it is the addition of a structurally independent detection axis that makes the DCD score non-zero for the one class of images currently guaranteed to produce near-zero scores.

Implementation recommendation for Phase 2: prioritize B4A12-3 SPC training alongside the existing PC backbone fusion (Phase 2 Upgrade Target #1) so both share the ViT backbone pass.
