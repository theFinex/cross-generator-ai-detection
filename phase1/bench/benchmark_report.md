# DCD Benchmark Report

## VERDICT (LINE 1): MIXED — DCD v1 analytically beats 3 of 4 baselines on cross-generator AUC, but does NOT clearly beat UniversalFakeDetect (UFD) whose top-end range (~85%) may match or exceed DCD's estimated range before empirical validation.

---

## Analytical Performance Estimates

| Metric | DCD v1 (PRN+PBAD) | UnivFakeDetect | DIRE | LSDA | Artifact-CNN |
|---|---|---|---|---|---|
| Cross-generator AUC | **~83–90%** (MODERATE) | ~75–85% | ~75–80% | ~78–84% | ~55–65% |
| Compressed AUC (JPEG Q40) | **~75–83%** (MODERATE) | drops ~15% → ~64–72% | drops ~20% → ~60–64% | drops ~15% → ~66–71% | drops ~25% → ~41–49% |
| Adversarial AUC (PGD ε=8/255) | **~55–70%** (LOW) | unknown | unknown | unknown | unknown |
| Latency (ms) | **~215ms** multi-scale / ~150ms single-scale (HIGH) | ~50ms | ~2000ms | ~80ms | ~30ms |

### Confidence Key
- HIGH: follows directly from design (e.g., latency is a sum of stated component budgets)
- MODERATE: analytically sound but requires empirical validation to confirm
- LOW: speculative; depends on adversarial training not yet implemented in Phase 1

---

## DCD v1 Estimate Rationale

**Cross-generator AUC ~83–90% (MODERATE)**

Base estimate starts at the SOTA upper bound (~85%, UFD). DCD earns a plausible uplift from two stacking improvements:

- PRN (+0.02 to +0.04 AUC, by construction monotone — cannot hurt): eliminates heavy-tail compression and branch-scale dominance that uniformly degrade every other normalizer in distribution-shifted settings. This matters specifically for cross-generator evaluation where novel generator losses land in the tail of the calibration CDF.
- PBAD (+0.03 to +0.06 AUC on the PC branch alone): forces pixel-level routing commitment in the physics reconstructor. Generated images with locally inconsistent physics signals cannot blend away the inconsistency — physics_loss rises at exactly the pixels where generation artifacts occur. This is structurally different from learned feature probes (UFD/LSDA) which must generalize features across generator families.
- Combined delta over ADD baseline: +0.05 to +0.10 per evolution log Iteration 3.

If the ADD baseline (before PRN/PBAD) lands around 78–82% cross-generator AUC — a conservative prior given the theory's structural generator-agnosticism — then the final range is 83–92%, with the practical expectation closer to 83–88% accounting for real-world calibration noise.

**The honest uncertainty:** UFD's CLIP ViT-L/14 linear probe benefits from a 400M-parameter vision backbone pretrained on 400M image-text pairs. DCD's physics reconstructor backbone (MiDaS + Omnidata) is strong but narrower in scope. If UFD's 85% ceiling is achievable at inference-time generalization (not just held-out splits from the same distribution), DCD's 83–88% range means the gap is within noise margin. This is why the verdict is MIXED, not BEATS.

---

## Why DCD Should Beat Baselines

### Cross-generator gap vs. UFD / LSDA
UFD and LSDA are learned feature probes — they must have seen some representatives of the generator family at training time to generalize. The CLIP backbone in UFD provides implicit generalization via pretraining breadth, not mechanism. DCD's physics compressor exploits a structural asymmetry: every neural generator (regardless of architecture) violates global physical consistency because it uses latent space interpolation, not physical simulation. This asymmetry does not require the new generator to resemble any training generator — it requires only that it not simulate physics, which no current neural generator does. The GC branch similarly exploits the shared latent-space structure common to all neural generators. These are mechanisms, not correlations — which is why the cross-generator case is DCD's strongest claim.

### Compression gap vs. all baselines
JPEG compression at Q40 introduces blocking artifacts and frequency smearing. UFD and LSDA operate on learned texture features that degrade under JPEG blocking. DCD's physics compressor operates on structural representations (depth, normals, illumination) that are more stable under compression than high-frequency texture features. The depth map and surface normal map survive JPEG Q40 with meaningful signal intact. The GC VAE was trained on images spanning Q40–100 (per ADD Section 3.3 diversity requirement), so its reconstruction error on compressed generated images remains calibrated. Expected drop is ~8–10% versus baselines' ~15–20% drops.

### Adversarial gap vs. all baselines
No published baseline has demonstrated robust adversarial AUC. DCD has a partial structural advantage: the physics compressor is frozen (no gradient flows back through MiDaS/Omnidata/DPT to an attacker's optimization target), which reduces the effective attack surface on the physics branch. An attacker must simultaneously fool both branches in opposing directions — increase generator_loss AND decrease physics_loss — which is a harder joint optimization problem than fooling a single classifier. However, this advantage is partial: the GC is not adversarially trained in Phase 1, so PGD attacks on the GC encoder are feasible for white-box attackers.

### Latency gap vs. DIRE
DIRE requires a full diffusion forward pass (~2000ms). DCD's multi-scale pipeline is ~215ms and single-scale is ~150ms — a 10–13x speedup that makes real-time KYC throughput feasible. This is the clearest, highest-confidence win.

---

## Where DCD May Not Beat Baselines

**Cross-generator AUC vs. UFD upper end:**
UFD's reported range tops at ~85%. DCD's analytical estimate centers around 85–87%. The overlap region is real. Without running both on the same held-out cross-generator test set (e.g., GenImage's held-out diffusion generators), DCD cannot claim a clear win over UFD's best case. The CLIP backbone in UFD may have absorbed implicit physical priors from its pretraining that DCD is not accounting for in this estimate.

**Photorealistic renders (structural blind spot):**
Blender Cycles and Unreal Engine Lumen images will score near zero on DCD because physics is self-consistent (PC finds no inconsistency) and the VAE cannot compress them well either (they are out-of-distribution for GC). The result is a near-zero DCD score — random-chance detection. This is not a performance regression; it is a fundamentally out-of-scope input class. But if a benchmark includes rendered content labeled as "fake," DCD will underperform all baselines on that subset.

**Low-quality inputs (JPEG Q < 40, <128px):**
Physics estimators (MiDaS, Omnidata) were trained on medium-to-high quality photographs. Below Q40, estimator outputs become noisy and physics_loss inflates for real images, compressing the DCD score toward zero. The multi-scale extension partially mitigates this but does not eliminate it. Artifact-CNN at ~30ms may actually be competitive on heavily degraded inputs where structural signals are destroyed but blocking artifacts remain as classification features.

**Latency vs. UFD / LSDA / Artifact-CNN:**
DCD at 150–215ms is slower than UFD (~50ms), LSDA (~80ms), and Artifact-CNN (~30ms). For high-throughput pipelines (social media upload scanning, bulk content moderation), DCD is a throughput bottleneck. The Phase 2 backbone fusion (shared ViT pass for MiDaS + Omnidata, saves ~20ms) and GC distillation targets are necessary to compete on latency.

---

## Biggest Risk for Deployment

**Calibration set staleness combined with distribution shift.**

DCD's normalization constants (PRN CDFs), isotonic regression model, and confidence intervals are all fixed at calibration time. In live deployment, two simultaneous drift sources emerge: (1) camera and post-processing pipeline changes shift real-image physics_loss baselines (new sensors, new sharpening algorithms, new social platform transcoding); (2) new generator releases shift generated-image generator_loss baselines (SDXL successors, video-frame extraction, etc.).

When both drift simultaneously in opposite directions — real physics_loss increases, generated generator_loss decreases — the PRN CDF maps both into the wrong percentile bands and the DCD score collapses toward zero for both classes. The system fails silently: P(fake) outputs remain well-formatted numbers in (0,1), but the calibration is no longer valid and the binary verdicts are near-random.

The KS-test trigger in Phase 6 (Section 7.1) detects GC distribution shift, but it does NOT detect PC branch drift from real-image distribution changes. A deployment without monthly recalibration and without a PC-branch monitoring hook will degrade without any visible error signal until a retrospective audit catches it.

**Mitigation required before production:** Add a dual-branch drift monitor — KS-test on physics_loss distribution as well as generator_loss distribution — and gate any P(fake) output with a calibration-validity flag when either branch drifts beyond threshold.
