══════════════════════════════════════════════════════
PHASE 1 HANDOFF — DCD (Dual Compression Divergence)
══════════════════════════════════════════════════════
Core Theory:           LOCKED — physics compressor vs generator compressor divergence
Novelty Status:        VERIFIED — no exact prior art found 2026-06-24
Winning Config:        PRN + PBAD (DCDNormalizerPRN + PBADReconstructor applied together)
Core Innovation:       Per-pixel branch-routing attention gate forces the physics reconstructor to commit to a single physical explanation per pixel, surfacing local inconsistencies in generated images that a flat shared decoder blends away — while PRN equalizes both compressor branches to U[0,1] before subtraction so neither branch can dominate the DCD score by raw-unit width alone.
Algorithm Phases:
  P1. Physics Compressor — MiDaS + Omnidata + DPT-Illumination → physics_loss (L1 + perceptual)
  P2. Generator Compressor — convolutional VAE trained on 2M synthetic images → generator_loss (MSE)
  P3. DCD Score Computation — PRN percentile-rank normalization of both branches → DCD = norm_physics - norm_generator
  P4. Multi-Scale Extension — 3 scales × up to 9 crops → 11 DCD scores aggregated via learned logistic weights
  P5. Confidence Calibration — isotonic regression to calibrated P(fake) + 200-bootstrap confidence interval
  P6. Online Adaptation — KS-test drift trigger → LoRA rank-8 fine-tune of GC encoder only (PC permanently frozen)
Known Weaknesses:
  1. Physics estimators (MiDaS, Omnidata) degrade on JPEG Q<40 and <128px inputs, inflating physics_loss for real images and compressing DCD scores toward zero — multi-scale partially mitigates but does not eliminate.
  2. Photorealistic renders (Blender Cycles, Unreal Engine Lumen) are a structural blind spot: physically self-consistent images produce low physics_loss AND low generator_loss, yielding near-zero DCD scores and random-chance detection; this entire input class is out-of-scope for Phase 1.
  3. White-box adversarial attack (PGD) can jointly suppress both branches (increase generator_loss, decrease physics_loss) — GC has no adversarial training in Phase 1, so the partial protection from a frozen PC is insufficient against adaptive attackers with local model access.
  4. Calibration set staleness: PRN CDFs, isotonic regression, and normalization constants are fixed at calibration time; simultaneous real-image distribution drift (new sensors/transcoding) and generator family drift cause silent score collapse with no visible error signal — KS-test trigger monitors GC branch only, not PC branch.
Baseline Delta:
  vs UnivFakeDetect: +0% to +5% cross-generator AUC (MIXED — DCD 83-90% vs UFD 75-85%; upper ranges overlap; no clear win without shared held-out evaluation)
  vs DIRE: +3% to +10% AUC, +10-13x speed (DCD 83-90% vs DIRE 75-80%; 215ms vs ~2000ms)
  vs LSDA: -1% to +12% AUC (DCD 83-90% vs LSDA 78-84%; DCD wins on cross-generator and compressed inputs)
  vs Artifact-CNN: +18% to +35% AUC (DCD 83-90% vs Artifact-CNN 55-65%; clear win except on heavily degraded inputs)
ADD Path:              C:/Users/moham/OneDrive/Documents/claude code/perfect-algo-dcd/phase1/algorithm_design.md
══════════════════════════════════════════════════════
