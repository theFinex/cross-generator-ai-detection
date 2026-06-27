# What Transfers and What Collapses: A Cross-Generator Study of AI-Generated Image Detection with Corrected Evaluation

**Mohamed Alaya** — ISIMG, Tunisia — mohamed.alaya@isimg.tn — ORCID 0009-0002-1668-1923

---

## Abstract

Detectors of AI-generated images report near-perfect accuracy, yet they are trained and tested on the same generators. We ask a sharper question: what happens on a generator the detector has never seen? We assemble a 14-generator benchmark from synthbuster-plus spanning modern systems — Stable Diffusion 1.3/1.4/2/XL, SD3, FLUX.1 (dev and schnell), DALL·E 2/3, Midjourney v5, Imagen 3, GLIDE, Adobe Firefly — and evaluate five detector families on one shared, leak-free leave-generators-out split with corrected metrics and bootstrap confidence intervals. Three findings hold. First, in-distribution accuracy does not predict cross-generator accuracy: a 2-D spectral classifier scores AUC 0.795 in-distribution but 0.523 (95% CI [0.46, 0.59], indistinguishable from chance) on unseen generators, and a fine-tuned ResNet18 falls from 0.949 to 0.790, with its worst unseen generator (Stable Diffusion 2) at chance (0.503). Second, cross-generator failure can be catastrophic: a hand-crafted physics detector scores 0.258 ([0.20, 0.33], confidently below chance) on Stable Diffusion 2 — fingerprint inversion, where fakes are labeled real. Third, only frozen foundation features generalize: a linear probe on frozen CLIP features holds 0.917 ([0.89, 0.94]) mean AUC across unseen generators, and a one-class model of the real-image manifold — which cannot sign-invert by construction — guarantees a floor (worst generator 0.611) where discriminative detectors reach chance or below. We then show the collapse is a function of training-generator diversity: under leave-one-generator-out (13 seen) the CNN recovers to 0.876 and the CLIP probe to 0.960, while the hand-crafted detectors stay weak (≤0.64) — diversity, not detector design, is the lever. A cross-architecture probe (diffusion-trained, tested on the ProGAN GAN) shows every detector does *better* on the older GAN than on unseen diffusion. We then test ways to improve the frozen-CLIP probe: feature-space extensions (DINOv2 ensembling, generator-direction removal, one-class fusion, reconstruction fusion) do not help, but simple five-crop test-time aggregation does — significantly, from 0.914 to 0.949 on the hard protocol (paired Δ = +0.035, CI [0.028, 0.042]), with the largest gains on the hardest generators. And we show cross-generator robustness does not transfer to a new *real* source: the CLIP probe's false-positive rate jumps from 5% to 49%. We document an evaluation pitfall on the way: a commonly-written rank-sum AUC returns 1−AUC and silently inverts results. We release the benchmark, the corrected evaluation, and all five baselines. We do not propose a new state-of-the-art detector; we provide the measurement that any such claim must survive.

---

## 1. Introduction

A deepfake detector is easy to build and easy to fool. Train a convolutional network on real photographs and images from a handful of generators, and it will separate them with near-perfect accuracy. Deploy it against next month's generator and accuracy falls toward a coin flip. This pattern is well known [1, 8, 22], but it is usually demonstrated on older GANs. The generative landscape has changed: denoising diffusion [14] now underlies latent diffusion [15], SDXL [17], SD3 [16], FLUX, DALL·E 2 and 3 [18], Midjourney, and Imagen 3, which produce images whose artifacts differ from the StyleGAN-era fingerprints most detectors were studied on.

We run the experiment that matters for deployment. We hold out entire generators, train on the rest, and measure how far performance falls — on one shared split, with bootstrap confidence intervals, so the gaps can be told apart from sampling noise.

A detector's in-distribution score says little about its cross-generator score. A 2-D spectral classifier scores AUC 0.795 when trained and tested on the same generators and 0.523 (CI [0.46, 0.59]) on generators it did not see — its confidence interval includes 0.5, so on unseen generators it is statistically indistinguishable from random guessing. A fine-tuned ResNet18 holds 0.949 in-distribution but drops to 0.790 across unseen generators, and to 0.503 — chance — on its hardest one (Stable Diffusion 2).

Cross-generator failure is sometimes worse than chance. A hand-crafted physics detector scores 0.258 on Stable Diffusion 2 (CI [0.20, 0.33], entirely below 0.5): it is not uninformative, it is *confidently wrong*, labeling fakes as real. Below-chance AUC is the signature of fingerprint inversion — an unseen generator whose artifacts lie opposite the learned direction pushes the score past the real class. We observe this robustly for the hand-crafted detector; the trained CNN is less prone to it but still reaches chance on its worst unseen generator, and its cross-generator mean is unstable across training splits (we measured 0.715 and 0.790 on two splits).

We then ask what, if anything, generalizes. Consistent with Ojha et al. [3], frozen features from a vision-language model trained only on real-world image–text pairs transfer: a linear probe on frozen CLIP features holds 0.917 mean AUC (CI [0.89, 0.94]) on unseen generators. We add one structural observation. A detector that models only the distribution of real images — a one-class model — cannot sign-invert: an unseen fake either looks like a real image (and evades, regressing toward chance) or does not (and is caught), but it can never push the score *below* chance the way a discriminative fingerprint can. Empirically the one-class CLIP model never drops below 0.611 on any of the 14 generators, while the hand-crafted detector reaches 0.258.

Finally, we surface a methodological hazard that nearly corrupted this study. A widely-copied "AUC without sklearn" implementation sorts scores in descending order and applies an ascending-rank formula, returning 1−AUC. A perfect detector reads 0.0. Mixed with a sign convention, this silently inverts conclusions — uniquely dangerous in a cross-generator setting, where genuine below-chance results occur and are indistinguishable from the bug without an orientation check.

**Contributions.**
- We assemble and release a 14-generator cross-generator benchmark of *modern* systems (FLUX, SD3, Imagen 3, DALL·E 3, Midjourney, SDXL, …) with a single shared leak-free leave-generators-out split and bootstrap confidence intervals.
- We show, with CIs, that in-distribution accuracy does not predict cross-generator accuracy: a spectral detector at 0.795 in-distribution is at chance (0.523) out-of-distribution, and a trained CNN drops to chance on its worst unseen generator.
- We show cross-generator failure can be confidently below chance (0.258, CI below 0.5) — fingerprint inversion — and that this is robust for hand-crafted detectors.
- We confirm frozen foundation features are the only family among five that generalizes (0.917), and we give a structural argument, with evidence, that one-class real-manifold modeling guarantees a no-collapse floor.
- We show the collapse is governed by training-generator diversity (leave-one-out over 13 generators recovers the CNN to 0.876 and the CLIP probe to 0.960, while hand-crafted detectors stay ≤0.64), quantify the CNN's seed variance (0.749 ± 0.018), and probe cross-architecture transfer to a GAN.
- We show how to improve the frozen-CLIP probe: feature-space extensions (DINOv2 ensemble, generator-direction removal, one-class fusion, reconstruction fusion) all fail, but simple five-crop test-time aggregation gives a paired-significant gain (0.914→0.949 three-seen, 0.961→0.972 leave-one-out), concentrated on the hardest generators — while a frozen-VAE reconstruction detector is at chance on modern generators (0.504).
- We show cross-generator robustness does not imply cross-real-source robustness: the CLIP probe's false-positive rate rises from 5% to 49% on a second real source.
- We document a concrete AUC-orientation bug and adopt a corrected, leakage-controlled protocol.

We explicitly do **not** claim a new best detector. The frozen-CLIP probe we use is from prior work; our role is to measure honestly across generators, with confidence intervals, and to characterize failure.

## 2. Related Work

**Artifact and frequency detection.** Wang et al. [1] showed CNN-generated images are separable with enough augmentation. Frank et al. [10] and Durall et al. [12] tied detectability to up-sampling signatures in the frequency spectrum, and Chandrasegaran et al. [23] revisited these Fourier-spectrum discrepancies; the complementary noise-residual stream traces back to manipulation-detection work [13]. Gragnaniello et al. [8] already warned these cues degrade across generator families. Our 2-D spectral baseline is in this tradition and reproduces both its in-distribution strength and its cross-generator collapse to chance on modern generators.

**Foundation-feature detection.** Ojha et al. [3] found that frozen CLIP [11] features, with a simple probe, generalize across generators far better than trained detectors. Cozzolino et al. [20] pushed CLIP-based detection further on out-of-distribution generators and laundered images, and self-supervised DINOv2 features [19] have been used similarly. Porcile et al. [24] showed that restricting to faces yields detectors that transfer across GAN and diffusion engines. Verdoliva [7] surveys this line. Our study uses the frozen-CLIP probe as the strong baseline and confirms its advantage holds, with confidence intervals, on FLUX/SD3-era images.

**Reconstruction-based detection.** DIRE [4] scores images by diffusion reconstruction error. These methods are powerful but tie the detector to a specific inverting model, which is itself a cross-generator liability; we do not evaluate DIRE here and note it as future work.

**Benchmarks.** Early face-manipulation benchmarks such as FaceForensics++ [2] gave way to multi-generator image benchmarks; GenImage [5] and Synthbuster [9] established cross-generator evaluation at scale. We build on synthbuster-plus, which labels both real/fake and the generating model, enabling clean leave-generators-out splits, and we restrict to a balanced, modern-generator subset for controlled comparison.

**Generalization studies.** Corvi et al. [21] and others have documented the difficulty of detecting diffusion-model images. Our contribution is a controlled, five-family, single-split, leak-free comparison on recent generators with corrected metrics and bootstrap CIs, plus the one-class floor argument.

## 3. Benchmark and Protocol

**Data.** We draw from synthbuster-plus, keeping real photographs (RAISE) and fakes from 14 generators: Stable Diffusion 1.3, 1.4, 2, XL; SD3-medium; FLUX.1-dev; FLUX.1-schnell; DALL·E 2; DALL·E 3; Midjourney v5; Imagen 3; GLIDE; Adobe Firefly. We sample 200 images per generator and 200 real images, center-crop to square and resize to 256×256, and store lossless PNG to avoid introducing new compression artifacts.

**Single shared leave-generators-out split.** All detectors use one split (seed 42). Real images are split 60/40 into a bank/train set and a held-out test set. Three generators are *seen* during training (FLUX.1-dev, FLUX.1-schnell, SD3-medium), split 60/40 into train and in-distribution-test fakes; the remaining 10 are *unseen*. Discriminative detectors train on (train reals + seen-generator train fakes); the one-class detector fits on train reals only. Every detector is evaluated on the same held-out test reals against each generator's fakes, reporting per-generator AUC. Test reals are disjoint from training reals; unseen generators never appear in training. In-distribution AUC is averaged over the three seen generators, consistent with the unseen averaging.

**Metrics and confidence intervals.** We compute AUC with `sklearn.roc_auc_score`, and report 95% confidence intervals from 1000 bootstrap resamples of the evaluation images. We verified a from-scratch rank-sum implementation that had been in use returns 1−AUC (a perfect detector scores 0.0) because it ranks descending; we replaced it. We also caught a tie-induced artifact: a near-constant feature produced a spurious AUC of 0.955 under a non-tie-corrected rank-sum that was, correctly measured, 0.515. All reported numbers use tie-corrected, orientation-checked AUC.

## 4. Detectors Evaluated

We compare five families, all on the identical protocol and split.

1. **DCD-4 physics features.** Four hand-crafted classical features motivated by camera physics: a power-spectrum power-law ratio, a noise–signal (shot-noise) correlation, local noise uniformity, and a mid-frequency energy ratio; logistic classifier.
2. **2-D reduced spectrum.** The central 64×64 of the log-magnitude FFT, standardized; histogram gradient-boosting classifier. A modern stand-in for spectral-fingerprint detection.
3. **ResNet18 (trained CNN).** ImageNet-pretrained ResNet18, fine-tuned end-to-end on seen generators.
4. **Frozen-CLIP probe.** A logistic probe on frozen CLIP ViT-L/14 image embeddings (the Ojha-style baseline).
5. **One-class CLIP (real-manifold).** A Ledoit-Wolf-regularized [25] Mahalanobis model of the real-image distribution in frozen CLIP space, scoring images by off-manifold distance. It never sees a fake during fitting; every generator is unseen by construction. For a fair comparison we average it over the same 10 unseen generators as the discriminative detectors.
6. **Reconstruction (VAE).** A training-free AEROBLADE/DIRE-style detector: each image is passed through a frozen Stable-Diffusion VAE (sd-vae-ft-mse) and scored by its reconstruction error, on the premise that latent-diffusion images reconstruct with lower error than real photos.

## 5. Results

**The headline (Table 1).** In-distribution scores do not predict cross-generator scores, and the confidence intervals make the gaps unambiguous. The 2-D spectral detector scores 0.795 in-distribution and 0.523 (CI [0.46, 0.59]) on unseen generators — its interval includes 0.5, so it is statistically at chance out-of-distribution. The trained CNN holds 0.949 in-distribution but drops to 0.790 (CI [0.74, 0.83]) across unseen generators, and to 0.503 on Stable Diffusion 2 — chance. Hand-crafted physics features are weak in-distribution (0.552) and at chance on average out-of-distribution (0.497), but on Stable Diffusion 2 they reach 0.258 (CI [0.20, 0.33]) — confidently below chance.

Only frozen foundation features hold up: the CLIP probe reaches 0.917 (CI [0.89, 0.94]) mean unseen AUC, and its worst generator is 0.717. The one-class CLIP model is weaker on average (0.702) but never collapses — its worst generator is 0.611, and where the hand-crafted detector inverts on SD2 (0.258) the one-class model scores 0.730.

**Table 1. Cross-generator detection on 14 modern generators (single shared leave-generators-out split, seed 42; train on FLUX.1-dev/schnell + SD3-medium). AUC via sklearn; 95% CI from 1000 bootstrap resamples.**

| Detector | In-distribution | Mean unseen [95% CI] | Worst generator |
|---|---|---|---|
| DCD-4 physics features | 0.552 | 0.497 [0.43, 0.57] | **0.258** (SD2) |
| 2-D reduced spectrum | 0.795 | 0.523 [0.46, 0.59] | 0.462 |
| ResNet18 (trained CNN) | 0.949 | 0.790 [0.74, 0.83] | 0.503 (SD2) |
| One-class CLIP (real-manifold) | — | 0.702 [0.63, 0.78] | **0.611** |
| Reconstruction (VAE, AEROBLADE-style) | — | 0.504 | 0.267 |
| Frozen-CLIP probe [3] | 0.995 | **0.917 [0.89, 0.94]** | 0.717 |

**Per-generator breakdown (Table 2).** The CLIP probe's difficulty concentrates on DALL·E 2 (0.717) and SD2 (0.769); it is near-perfect on DALL·E 3 (1.000), Imagen 3 (0.976), and Midjourney v5 (0.968). The CNN's worst case is a different generator (SD2 at chance), and the hand-crafted detector's worst case is below chance on SD2 — which generator breaks a detector depends on the detector, and cannot be read off its in-distribution behavior.

**Table 2. Per-generator unseen AUC (selected; same shared split).**

| Generator | ResNet18 | CLIP probe | One-class CLIP |
|---|---|---|---|
| stable-diffusion-2 | 0.503 | 0.769 | 0.730 |
| stable-diffusion-xl | 0.749 | 0.945 | 0.755 |
| dalle2 | 0.751 | 0.717 | 0.644 |
| firefly | 0.762 | 0.927 | 0.611 |
| midjourney-v5 | 0.865 | 0.968 | 0.702 |
| dalle3 | 0.956 | 1.000 | 0.863 |

**Effect of training-generator diversity (Table 3).** The three-seen setting above is the hard case. Under leave-one-generator-out — train on 13 generators, test on the held-out one, rotated over all 14 — the trainable detectors improve sharply. The CNN rises from a 5-seed mean of 0.749 (±0.018) to 0.876, and its worst generator from chance to 0.801; the CLIP probe rises from 0.917 to 0.960. The hand-crafted detectors barely move (DCD 0.497→0.637, spectrum 0.523→0.601) — more training generators give them no transferable signal. The one-class model never trains on generators, so it is unchanged (0.704). Training-generator diversity, not detector cleverness, is the main lever on cross-generator accuracy; but in deployment one rarely holds 13 generators of next month's model, which is why the few-generator regime is the realistic one.

**Table 3. Mean unseen AUC vs. number of seen generators (same benchmark; 95% CI, or ±std over 5 seeds for the CNN).**

| Detector | 3 seen generators | 13 seen (leave-one-out) |
|---|---|---|
| DCD-4 physics | 0.497 [0.43, 0.57] | 0.637 [0.59, 0.69] |
| 2-D reduced spectrum | 0.523 [0.46, 0.59] | 0.601 [0.58, 0.62] |
| ResNet18 (trained CNN) | 0.749 ± 0.018 | **0.876 [0.85, 0.90]** |
| One-class CLIP | 0.702 [0.63, 0.78] | 0.704 [0.67, 0.74] |
| Frozen-CLIP probe | 0.917 [0.89, 0.94] | **0.960 [0.94, 0.98]** |

**Cross-architecture transfer (Table 4).** Our 14 generators are all diffusion models. To probe a true architecture shift, we test the diffusion-trained detectors (three-seen protocol) on ProGAN, a 2018 GAN, against the same RAISE test reals. Every detector scores *higher* on ProGAN than on unseen diffusion generators: older GANs leave stronger, more detectable traces than modern diffusion. The CLIP probe transfers at 0.892, the CNN at 0.848, and the one-class model reaches 0.966. One confound: the ProGAN images are LSUN scenes, a different content domain from the RAISE reals, so the one-class number in particular conflates "off-manifold because GAN" with "off-manifold because different content." We report this as a cross-architecture *probe*, not a clean ablation; the qualitative result — diffusion-trained detectors transfer to GANs, and GANs are easier than modern diffusion — survives the confound.

**Table 4. Diffusion-trained detectors tested on ProGAN (GAN), vs. their diffusion-unseen mean.**

| Detector | ProGAN (GAN) [95% CI] | Diffusion-unseen (ref.) |
|---|---|---|
| DCD-4 physics | 0.643 [0.56, 0.73] | 0.497 |
| 2-D reduced spectrum | 0.618 [0.55, 0.68] | 0.523 |
| ResNet18 (trained CNN) | 0.848 [0.79, 0.90] | 0.790 |
| Frozen-CLIP probe | 0.892 [0.85, 0.93] | 0.917 |
| One-class CLIP | 0.966 [0.94, 0.99] | 0.702 |

**Improving the frozen-CLIP probe (Table 5).** The CLIP probe is the strongest detector; we asked which extensions improve it. *Feature-space* additions do not: concatenating frozen DINOv2 features, Generator-Direction Removal (projecting out the linear subspace separating the training generators, to force generator-invariance), a fused one-class floor, and a reconstruction-cue meta-ensemble (CLIP + VAE error) all match or *reduce* mean AUC. The *input*, however, is the lever. Aggregating CLIP features over five crops (center + four corners) of each image — preserving the local generation artifacts that a single center-crop-and-resize discards — improves the probe by a significant margin: from 0.914 to 0.949 on the three-seen protocol (paired bootstrap Δ = +0.035, 95% CI [0.028, 0.042]) and from 0.961 to 0.972 under leave-one-out (Δ = +0.011, [0.007, 0.016]). The gain is largest on the hardest generators (DALL·E 2 0.66→0.71, SD2 0.88→0.92, SDXL 0.93→0.98). Five-crop aggregation is a known test-time technique; our finding is that it, and not feature ensembling or generator-invariance objectives, is what improves cross-generator detection — and that it concentrates its gain exactly where the probe is weakest.

**Table 5. Improving the frozen-CLIP probe (mean unseen AUC; the 5-crop improvement is paired-bootstrap significant).**

| Configuration | 3 seen | LOO (13 seen) |
|---|---|---|
| CLIP single-crop probe (baseline) | 0.914 | 0.961 |
| + DINOv2 features | 0.897 | 0.958 |
| + DINOv2 + Generator-Direction Removal | 0.889 | 0.933 |
| + DINOv2 + GDR + one-class floor | 0.872 | 0.930 |
| CLIP + reconstruction meta-ensemble | 0.918 | 0.956 |
| **5-crop CLIP aggregation (ours)** | **0.949** | **0.972** |

**Real-source sensitivity.** Cross-generator robustness does not imply robustness to a new *real* distribution. The CLIP probe wrongly flags 5% of held-out RAISE reals as fake (by design) but **48.8%** of real photographs from a different source (faces, a different content domain) — almost a coin flip. A detector that generalizes across generators can still collapse when the real images shift. The one-class Mahalanobis model is, in addition, poorly threshold-calibrated at the 200-image scale (its off-manifold distances do not transfer from the fitting reals to held-out reals), which is a concrete argument for a larger and broader real set.

**Robustness probe.** On a separate in-distribution face benchmark (real vs. AI faces, 10k train / 3k test), the fine-tuned ResNet18 reaches 0.960 AUC and degrades gracefully under benign post-processing: JPEG q25 0.945, 0.5× resize 0.913, Gaussian blur 0.892. Robustness to common operations is therefore *not* the primary failure mode; cross-generator transfer is. Deliberate adversarial post-processing is a separate, known fragility [6] that we do not study here.

## 6. Analysis

**Why detectors collapse — and invert.** A discriminative detector learns the direction in feature space that separates *its* training fakes from real images. For an unseen generator whose artifacts lie along a different — sometimes opposite — direction, the score can land on the wrong side of the boundary. When it does, AUC falls *below* 0.5: the detector is confidently wrong, not merely uninformative. We see this most clearly in the hand-crafted physics detector, whose four fixed features point the wrong way on Stable Diffusion 2 (0.258, CI below 0.5). The trained CNN, with millions of parameters, is less prone to outright inversion but still loses its signal on its hardest unseen generator (SD2, 0.503) and gives up 0.16 AUC on average (0.949 → 0.790). Its cross-generator number is also unstable: across two training splits we measured 0.715 and 0.790, a reminder that small training sets make cross-generator behavior noisy.

**Why frozen features transfer.** CLIP features are optimized on hundreds of millions of real image–text pairs with no fake-detection objective. The geometry of "real photographs" they encode is generator-agnostic; distance from that geometry is a property of synthetic images regardless of which model produced them. Fine-tuning destroys this by carving the space around specific training fakes.

**The one-class floor.** A one-class model scores only "how unlike real is this?" It assigns no learned meaning to any particular fake fingerprint, so it cannot invert: the worst an unseen fake can do is resemble real images and regress the AUC toward 0.5. This is the structural reason the one-class CLIP model never drops below 0.611, while the hand-crafted detector reaches 0.258. The price is lower mean AUC (0.702 vs. 0.917). A detector that must never be confidently wrong on an unseen generator — a reasonable deployment requirement — should retain a one-class component.

**The evaluation pitfall.** The rank-sum AUC bug and the tie artifact both produced plausible-looking numbers (a "below-chance" detector; a "0.955" feature) that were measurement errors. In a cross-generator setting, where genuine below-chance results occur, such bugs are uniquely dangerous because they are indistinguishable from findings without an orientation check. We recommend always validating an AUC implementation on a perfect-separation case.

## 7. Limitations

This study is diagnostic, not a new detector, and its scope is bounded. (L1) The real images come from a single source (RAISE); we show this matters — the CLIP probe's false-positive rate rises from 5% on held-out RAISE reals to 48.8% on a second real source, and the one-class Mahalanobis model is poorly threshold-calibrated at this scale — so a larger, multi-source real set is the most important extension. (L2) Our 14 generators are diffusion models; our only GAN result (ProGAN) introduces a content-domain shift (LSUN scenes) alongside the architecture shift, so it is a probe, not a clean cross-architecture ablation — a matched-content GAN benchmark is needed. (L3) We sample 200 images per generator; the trained CNN's three-seen cross-generator result is high-variance (0.749 ± 0.018 over 5 seeds; 0.715–0.790 across splits), which is itself a finding — small training sets make cross-generator behavior unstable. We report bootstrap CIs over images and ±std over seeds for the CNN. (L4) We evaluate a frozen-VAE reconstruction detector but not full DDIM-inversion DIRE or test-time adaptation. (L5) Our best detector (5-crop CLIP aggregation, 0.949 three-seen) improves on the frozen-CLIP baseline by a significant but modest margin and still leaves DALL·E 2 (0.71) and the few-generator regime as open problems; a fundamentally stronger cross-generator detector remains open.

## 8. Conclusion

In-distribution accuracy is the wrong number to report for an AI-image detector. On a 14-generator benchmark of modern systems, with confidence intervals, a spectral detector that scores 0.795 in-distribution is at chance (0.523) on unseen generators, a trained CNN drops to chance on its worst unseen generator, and a hand-crafted detector goes confidently below chance. Among five families, only frozen foundation features generalize (0.917), and only a one-class real-manifold model is structurally immune to confident inversion (worst-case 0.611). The collapse is governed by training-generator diversity — with 13 seen generators the CNN recovers to 0.876 and the CLIP probe to 0.960 — but the realistic deployment case is few-generator, and the hand-crafted detectors never generalize regardless. The one lever that helps is preserving the image: five-crop test-time aggregation lifts the CLIP probe to 0.949/0.972, a paired-significant gain concentrated on the hardest generators, where feature ensembling and invariance objectives do not. We release the benchmark, the corrected evaluation, and the baselines so that future claims of generalization are measured against unseen generators, with orientation-checked metrics and confidence intervals, rather than against the generators a detector was trained on.

## References

[1] S.-Y. Wang, O. Wang, R. Zhang, A. Owens, A. A. Efros. "CNN-generated images are surprisingly easy to spot... for now." CVPR 2020.

[2] A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies, M. Nießner. "FaceForensics++: Learning to detect manipulated facial images." ICCV 2019.

[3] U. Ojha, Y. Li, Y. J. Lee. "Towards universal fake image detectors that generalize across generative models." CVPR 2023.

[4] Z. Wang, J. Bao, W. Zhou, W. Wang, H. Hu, H. Chen, H. Li. "DIRE for diffusion-generated image detection." ICCV 2023. arXiv:2303.09295.

[5] M. Zhu, H. Chen, Q. Yan, et al. "GenImage: A million-scale benchmark for detecting AI-generated image." NeurIPS Datasets and Benchmarks 2023. arXiv:2306.08571.

[6] N. Carlini, H. Farid. "Evading deepfake-image detectors with white- and black-box attacks." CVPRW 2020. arXiv:2004.00622.

[7] L. Verdoliva. "Media forensics and DeepFakes: an overview." IEEE Journal of Selected Topics in Signal Processing 14(5), 2020.

[8] D. Gragnaniello, D. Cozzolino, F. Marra, G. Poggi, L. Verdoliva. "Are GAN generated images easy to detect? A critical analysis of the state-of-the-art." ICME 2021.

[9] Q. Bammey. "Synthbuster: Towards detection of diffusion model generated images." IEEE Open Journal of Signal Processing, 2024.

[10] J. Frank, T. Eisenhofer, L. Schönherr, A. Fischer, D. Kolossa, T. Holz. "Leveraging frequency analysis for deep fake image recognition." ICML 2020. arXiv:2003.08685.

[11] A. Radford, J. W. Kim, C. Hallacy, et al. "Learning transferable visual models from natural language supervision." ICML 2021. arXiv:2103.00020.

[12] R. Durall, M. Keuper, J. Keuper. "Watch your up-convolution: CNN based generative deep neural networks are failing to reproduce spectral distributions." CVPR 2020. arXiv:2003.01826.

[13] P. Zhou, X. Han, V. I. Morariu, L. S. Davis. "Learning rich features for image manipulation detection." CVPR 2018.

[14] J. Ho, A. Jain, P. Abbeel. "Denoising diffusion probabilistic models." NeurIPS 2020. arXiv:2006.11239.

[15] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, B. Ommer. "High-resolution image synthesis with latent diffusion models." CVPR 2022.

[16] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, et al. "Scaling rectified flow transformers for high-resolution image synthesis." ICML 2024 (Stable Diffusion 3). arXiv:2403.03206.

[17] D. Podell, Z. English, K. Lacey, A. Blattmann, et al. "SDXL: Improving latent diffusion models for high-resolution image synthesis." ICLR 2024. arXiv:2307.01952.

[18] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, M. Chen. "Hierarchical text-conditional image generation with CLIP latents." arXiv:2204.06125, 2022 (DALL·E 2).

[19] M. Oquab, T. Darcet, T. Moutakanni, et al. "DINOv2: Learning robust visual features without supervision." TMLR 2024. arXiv:2304.07193.

[20] D. Cozzolino, G. Poggi, R. Corvi, M. Nießner, L. Verdoliva. "Raising the bar of AI-generated image detection with CLIP." CVPRW 2024. arXiv:2312.00195.

[21] R. Corvi, D. Cozzolino, G. Zingarini, G. Poggi, K. Nagano, L. Verdoliva. "On the detection of synthetic images generated by diffusion models." ICASSP 2023. arXiv:2211.00680.

[22] Z. Yan, Y. Zhang, X. Yuan, S. Lyu, B. Wu. "DeepFakeBench: A comprehensive benchmark of deepfake detection." NeurIPS Datasets and Benchmarks 2023. arXiv:2307.01426.

[23] K. Chandrasegaran, N.-T. Tran, N.-M. Cheung. "A closer look at Fourier spectrum discrepancies for CNN-generated images detection." CVPR 2021. arXiv:2103.17195.

[24] G. J. A. Porcile, J. Gindi, S. Mundra, J. R. Verbus, H. Farid. "Finding AI-generated faces in the wild." CVPRW 2024. arXiv:2311.08577.

[25] O. Ledoit, M. Wolf. "A well-conditioned estimator for large-dimensional covariance matrices." Journal of Multivariate Analysis 88(2), 2004.
