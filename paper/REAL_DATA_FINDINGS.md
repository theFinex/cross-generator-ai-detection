# DCD — Real-Data Findings (2026-06-25)

First honest evaluation on **real** images (not the synthetic proxy).

## Data
- Dataset: `JamieWithofs/Deepfake-and-real-images` (HuggingFace), 256×256 face photos.
- 1000 real + 1000 AI-generated, saved as **lossless PNG** (no added JPEG artifacts) to
  `~/Downloads/dcd_data/jamiewithofs_deepfake_and_real_images/{real,fake}`.
- Eval: center-crop 256×256 grayscale, honest **sklearn `roc_auc_score`**, 5-fold CV.

## CRITICAL BUG FOUND: `paper/src/utils.py::compute_auc` is inverted
- It sorts **descending** then applies the ascending-rank Wilcoxon formula → returns **1 − true_AUC**.
- Proof: a perfect detector (score = label) returns **0.0**, not 1.0.
- **Consequence:** every AUC in the paper is wrong. The headline "neural DCD AUC = 0.278"
  is really **true AUC ≈ 0.722** on the proxy. The §6.2 "below-chance / calibration mismatch"
  analysis is explaining a **metric artifact**, not a real phenomenon.
- The CPU "1.000" only looked correct because that benchmark path manually passed `-scores`.
- **Action required:** fix `compute_auc` (use ascending ranks / just call sklearn) and re-report
  every number in the paper.

## Second finding: neural DCD was never trained
- `paper/src/algorithm.py` uses **randomly-initialized lightweight CNNs** ("No pretrained weights…
  trained from scratch") instead of the MiDaS/Omnidata/DPT + trained-VAE architecture the paper describes.
- The reported proxy numbers come from an **untrained random network**, not the real design.

## Honest real-data results (true AUC, 5-fold CV, n=2000)

| Method | true AUC | notes |
|---|---|---|
| DCD hand-crafted fusion (CPU) | 0.569 | the shipped combination |
| DCD 4 features, learned fusion | 0.641 | logistic on the 4 classical features |
| Best single DCD feature (1/f⁴ PSD ratio) | 0.599 | weak but real |
| Radial log-PSD (Durall 2020 / Frank 2020) | 0.693 | canonical spectral fingerprint |
| **2D reduced spectrum + gradient boosting** | **0.772** | grid artifacts + nonlinear model |

Note: the earlier "noise_uniformity AUC 0.955" was a **tie artifact** of the buggy `compute_auc`
(the feature is ≈0 for almost all images); sklearn says 0.515 (chance). The Poisson-noise
hypothesis does **not** transfer to compressed 256px web images.

## Interpretation
- The DCD physics features carry only a **weak** real signal (~0.6).
- Richer spectral features + a nonlinear model already reach **0.77**, and the trend is clearly
  upward (0.57 → 0.64 → 0.69 → 0.77 as features/models improve).
- **The task is winnable.** A trained deep model on raw pixels should reach publishable
  performance (0.9+). That is the next experiment (GPU available; light load on 2k images).

## Reproduce
```
python data/download_shards.py 1000          # -> ~/Downloads/dcd_data/...
python bench/run_real_eval.py                # hand-crafted DCD on real data
python bench/run_real_combo.py               # learned fusion of DCD features
python bench/spectral_ceiling.py             # radial spectral fingerprint
```
All result JSONs land in `paper/bench/`.
