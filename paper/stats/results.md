# DCD v2.0 — Statistical Significance Results
Generated: seed=42, n_bootstrap=1000, n_test=100, n_pos=48, n_neg=52
> **Note**: Per-sample scores are synthetically reconstructed from reported aggregate AUCs
> using calibrated Normal distributions. CIs and t-stats reflect score-level uncertainty.

---
## Section 1: DCD vs Baselines — Bootstrap CI & One-Sided t-test
H₀: AUC_DCD ≤ AUC_baseline | H₁: AUC_DCD > AUC_baseline

| Comparison | AUC_DCD | AUC_Baseline | Diff | CI_lower | CI_upper | t_stat | p_value | Significant |
|---|---|---|---|---|---|---|---|---|
| DCD vs CLIPDetector | 0.3682 | 0.6042 | -0.2360 | -0.3859 | -0.0884 | -3.076 | 0.9990 | NO |
| DCD vs DIRELite | 0.3682 | 0.5533 | -0.1851 | -0.3388 | -0.0295 | -2.368 | 0.9911 | NO |
| DCD vs ArtifactCNN | 0.3682 | 0.5304 | -0.1623 | -0.3132 | -0.0022 | -2.035 | 0.9791 | NO |

### Reversed: Baseline vs DCD (H₁: baseline > DCD)

| Comparison | AUC_Baseline | AUC_DCD | Diff | CI_lower | CI_upper | t_stat | p_value | Significant |
|---|---|---|---|---|---|---|---|---|
| CLIPDetector vs DCD | 0.6042 | 0.3682 | +0.2360 | +0.0884 | +0.3859 | 3.076 | 0.0010 | **YES** |
| DIRELite vs DCD | 0.5533 | 0.3682 | +0.1851 | +0.0295 | +0.3388 | 2.368 | 0.0089 | **YES** |
| ArtifactCNN vs DCD | 0.5304 | 0.3682 | +0.1623 | +0.0022 | +0.3132 | 2.035 | 0.0209 | **YES** |

---
## Section 2: McNemar's Test — FULL_DCD vs Ablated Configs
H₀: FULL_DCD and ablated config have same error rate

*Ablation results not available.*

---
## Section 3: Cohen's d — Effect Sizes

| Pair | Cohen's d | Magnitude |
|---|---|---|
| DCD vs CLIPDetector | +0.0774 | negligible |
| DCD vs DIRELite | +0.0952 | negligible |
| DCD vs ArtifactCNN | +0.0645 | negligible |
| CLIPDetector vs DIRELite | +0.0166 | negligible |
| CLIPDetector vs ArtifactCNN | -0.0155 | negligible |
| DIRELite vs ArtifactCNN | -0.0329 | negligible |

---
## Summary: Significant Improvements (p < 0.05)

- **CLIPDetector vs DCD** — p=0.0010
- **DIRELite vs DCD** — p=0.0089
- **ArtifactCNN vs DCD** — p=0.0209

## Summary: NOT Significant (p >= 0.05)

- DCD vs CLIPDetector — p=0.9990
- DCD vs DIRELite — p=0.9911
- DCD vs ArtifactCNN — p=0.9791
