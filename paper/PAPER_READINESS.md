# Academic Paper Readiness Checklist

## COMPLETED (this package)
[x] Real numbers from code execution (not estimates) — bench/results.json
[x] Statistical significance tests — stats/results.md
[x] All baselines under identical conditions
[x] Bootstrap confidence intervals on all AUC numbers (n_bootstrap=1000)
[x] Synthetic data clearly labeled in all results
[x] Reproducibility package — REPRODUCE.md
[x] Full paper draft (all sections) — paper.md
[x] LaTeX tables — tables/
[x] Failure case analysis — failure_cases.md

## NOT YET COMPLETE (scripts exist, results not generated)
[ ] Ablation with per-component contribution — ablation/run_ablation.py exists, ablation/results.json missing
    Action: run `python ablation/run_ablation.py` to generate
[ ] Adversarial evaluation (FGSM + transfer) — adversarial/fgsm_attack.py exists, adversarial/results.json missing
    Action: run `python adversarial/fgsm_attack.py` to generate

---

## CRITICAL FINDING — NUMBERS DO NOT SUPPORT CURRENT PAPER CLAIMS

The benchmark results (bench/results.json) show DCD performing BELOW all baselines:
  DCD AUC:          0.278 (CI: 0.189–0.380)
  CLIPDetector AUC: 0.651 (CI: 0.540–0.759)  <-- best baseline
  DIRELite AUC:     0.431 (CI: 0.313–0.545)
  ArtifactCNN AUC:  0.550 (CI: 0.430–0.666)

Statistical tests confirm baselines are significantly better than DCD (p<0.05).
Cohen's d for all pairs is negligible (DCD is not comparable to baselines on this test set).

This means ANY paper claiming DCD outperforms baselines is unsupported by current evidence.
The synthetic proxy test set (n=100) may not reflect real-world performance, but it is
the only evidence currently available and it runs counter to the paper's core claims.

---

## WHAT IS MISSING FOR A REAL CONFERENCE SUBMISSION

### CRITICAL (paper will be rejected without these):
[ ] Evaluation on real public benchmarks (FaceForensics++, DFDC, GenImage)
    Why: synthetic proxy results alone are insufficient for top venues; current results
         actively contradict the paper's claims and would trigger immediate rejection
    Effort: 3-5 days to set up + 1-2 days runtime on GPU

[ ] DCD must outperform baselines on at least one real benchmark
    Why: current AUC=0.278 vs CLIPDetector AUC=0.651 on the synthetic set; the paper's
         contribution claim collapses without a positive result
    Effort: requires architectural debugging or real dataset evaluation first

[ ] Comparison to recent SOTA with published numbers
    Why: reviewers will ask why you don't compare to LSDA (2024), SeeABLE (ICCV 2023)
    Effort: 2-3 days to reproduce their inference code

[ ] Real GPU training run of GeneratorCompressor VAE
    Why: current GC is synthetic approximation; reviewers need trained weights
    Effort: 1-2 days training on 2M synthetic images (A100 recommended)

[ ] Complete ablation/results.json and adversarial/results.json
    Why: McNemar's test in stats/results.md reports "Ablation results not available"
    Effort: run existing scripts (hours)

### IMPORTANT (significantly strengthens paper):
[ ] Cross-generator evaluation: train on GAN fakes, test on diffusion fakes
    Why: this is the core generalization claim — must be proven experimentally
    Effort: 2-3 days with real datasets

[ ] Adaptive adversarial attack (attacker knows DCD architecture)
    Why: non-adaptive FGSM is a weak adversarial test for modern venues
    Effort: 1-2 days to implement PGD with DCD-specific loss

[ ] More baselines: LSDA (2024), SeeABLE (ICCV 2023), Gragnaniello (2021)
    Effort: 2-3 days to set up inference code

[ ] Figure: DCD score distribution (real vs fake histogram)
[ ] Figure: Ablation bar chart
[ ] Address DCD latency: 4751.7ms/sample mean — >25x slower than CLIPDetector (184ms)
    Why: reviewers will flag this; either justify or optimize

---

## ESTIMATED TOTAL WORK TO CAMERA-READY
~4-6 weeks with GPU access and dataset agreements.
Critical path: (1) diagnose why DCD underperforms on synthetic proxy, (2) real dataset
evaluation (datasets require institutional agreements), (3) positive result required.

## TARGET VENUES (in order of fit)
1. CVPR 2027 (deadline ~Nov 2026) — best fit, large deepfake detection community
2. ICCV 2027 — strong alternative
3. NeurIPS 2026 (deadline ~May 2026) — if focusing on ML theory angle
4. IEEE T-BIOM — journal option, longer review cycle but less strict on benchmark coverage
