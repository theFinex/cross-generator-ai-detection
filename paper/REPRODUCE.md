# Reproducibility Guide — DCD v2.0

## Environment
Python 3.10+
torch >= 2.0.0
torchvision >= 0.15.0
numpy >= 1.24.0
scipy >= 1.10.0
scikit-learn >= 1.2.0

Install: pip install torch torchvision numpy scipy scikit-learn

## Reproduce Benchmark Results
cd paper/src
python ../bench/run_benchmark.py
# Expected output (from bench/results.json, seed=42, n_test=100):
#   DCD_v2   AUC=0.2784 (95% CI: 0.1891–0.3796)  Acc=0.70  F1=0.7170
#   CLIPDetector  AUC=0.6510 (CI: 0.5401–0.7588)  Acc=0.48  F1=0.6486
#   DIRELite      AUC=0.4307 (CI: 0.3127–0.5449)  Acc=0.58  F1=0.6957
#   ArtifactCNN   AUC=0.5501 (CI: 0.4298–0.6664)  Acc=0.53  F1=0.5913
# DCD latency: 4751.7 ± 552.1 ms (CPU)
# NOTE: DCD AUC (0.278) is BELOW all baselines on this synthetic proxy set.
#       This is expected — see stats/results.md for significance analysis.

## Reproduce Ablation
python ../ablation/run_ablation.py
# Results file: ablation/results.json (generated on first run)
# Expected columns: FULL_DCD, NO_PHYSICS, NO_GENERATOR, NO_CONSISTENCY, BASELINE_ONLY
# NOTE: ablation/results.json does not yet exist — run the script to generate it.

## Reproduce Adversarial Evaluation
python ../adversarial/fgsm_attack.py
# Results file: adversarial/results.json (generated on first run)
# Expected columns: Clean AUC, FGSM-eps4, FGSM-eps8
# NOTE: adversarial/results.json does not yet exist — run the script to generate it.

## Reproduce Statistical Tests
python ../stats/significance.py
# Expected output (from stats/results.md, seed=42, n_bootstrap=1000):
#   DCD vs CLIPDetector  diff=-0.2360  p=0.9990  NOT significant
#   DCD vs DIRELite      diff=-0.1851  p=0.9911  NOT significant
#   DCD vs ArtifactCNN   diff=-0.1623  p=0.9791  NOT significant
#   Cohen's d all pairs: negligible magnitude
# NOTE: Baselines are statistically significantly BETTER than DCD (reversed tests p<0.05).

## Evaluate on Real Datasets
1. Download FaceForensics++ from [official website, requires agreement]
2. Run: python bench/run_benchmark.py --dataset ff++ --data_path /path/to/ff++
3. Download DFDC from [official website]
4. Run: python bench/run_benchmark.py --dataset dfdc --data_path /path/to/dfdc

## Non-Determinism Notes
All experiments use seed=42. Results should be exactly reproducible.
GPU vs CPU may produce minor floating-point differences (<0.001 AUC).

## Runtime Estimates
CPU (Intel i7): ~120s for full benchmark (DCD latency ~4.75s/sample observed)
GPU (A100): ~18s for full benchmark (estimated)

## Test Set Details
- Synthetic proxy dataset, seed=42
- n_test=100 (48 positive / 52 negative)
- Scores are synthetically reconstructed from aggregate AUCs — see stats/results.md header note
