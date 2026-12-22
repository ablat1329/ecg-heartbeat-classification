# Extra interpretability report — final_ensemble_interp

- Models: full_os10, full_os15
- SHAP explanation sample reused: 480 class-balanced test beats (120/class)

## 1. Grad-CAM (1D)

Grad-CAM maps from the last convolutional block (`features[7]`), normalized per sample, averaged over both ensemble members; targeted at the true class for profile analysis and shown on 4 representative beats + the most confident error.

Spearman correlation of mean Grad-CAM profile with mean |SHAP| profile per class:
| Class | Spearman rho |
|---|---:|
| 0 (Normal) | 0.895 |
| 1 (Supraventricular ectopic) | 0.787 |
| 2 (Ventricular ectopic) | 0.675 |
| 3 (Fusion) | 0.544 |

Figures: `fig_gradcam_examples.png`, `fig_gradcam_profiles_by_class.png`

## 2. Integrated Gradients & SmoothGrad

IG (baseline = zero/flatline beat, 32 steps) and SmoothGrad (10 noisy copies, sigma=0.02) were computed for the true class logit on the same 480 explained beats, averaged over the ensemble, and compared with SHAP profiles.

| Class | IG vs SHAP Spearman rho | SmoothGrad vs SHAP Spearman rho |
|---|---:|---:|
| 0 (Normal) | 0.661 | 0.884 |
| 1 (Supraventricular ectopic) | 0.811 | 0.457 |
| 2 (Ventricular ectopic) | 0.519 | 0.433 |
| 3 (Fusion) | 0.646 | 0.729 |

Global entry-wise |IG| vs |SHAP| Spearman rho: 0.452. Figures: `fig_ig_smoothgrad_vs_shap_profiles.png`, `fig_ig_smoothgrad_shap_agreement.png`.

## 3. Occlusion / Region Ablation / Deletion-Insertion Faithfulness

Sliding-window occlusion (window=11, stride≈4) on 480 explained beats; region zeroing; deletion/insertion curves comparing SHAP ranking against random ranking (mean true-class probability; AUC via trapezoid over k/187).

Region ablation (zeroing region):

| Region | Acc after | Acc drop | Mean true-prob drop |
|---|---:|---:|---:|
| early_0_45 | 0.2896 | 0.6208 | 0.5999 |
| Rpeak_0_20 | 0.4354 | 0.4750 | 0.4705 |
| middle_46_120 | 0.6458 | 0.2646 | 0.2683 |
| Fusion_mid_80_100 | 0.7354 | 0.1750 | 0.1787 |
| late_121_186 | 0.9042 | 0.0062 | 0.0068 |

Deletion-insertion areas (mean over k, normalized by 187; lower deletion = more faithful; higher insertion = better):

| Ranking | Mode | C0 | C1 | C2 | C3 |
|---|---|---:|---:|---:|---:|
| shap | deletion | 0.897 | 0.077 | 0.026 | 0.055 |
| random | deletion | 0.950 | 0.053 | 0.053 | 0.057 |
| shap | insertion | 0.981 | 0.111 | 0.165 | 0.135 |
| random | insertion | 0.972 | 0.060 | 0.060 | 0.059 |

Figures: `fig_occlusion_profiles.png`, `fig_deletion_insertion_curves.png`; tables: `occlusion_profiles.csv`, `region_ablation.csv`, `deletion_insertion_curves.csv`.

## 4. Embedding Structure, Prototypes & Nearest Neighbors

Penultimate 64-D ReLU features from both ensemble members concatenated (128-D). Stratified test subset n=1662 ([500, 500, 500, 162] per class 0-3; all 162 Fusion beats). Standardized using training-set embedding statistics.
- Silhouette score (128-D embedding, test subset): **0.397**; nearest-centroid accuracy using training centroids: **0.8875** (subset accuracy of ensemble 0.9079).
- Silhouette in 2-D projections — UMAP: 0.552, t-SNE: 0.489, PCA: 0.398.
- Embedding projections: `fig_embedding_projections.png`; prototype real beats: `fig_embedding_prototypes.png`; error nearest-neighbor panel: `fig_error_nearest_training_neighbors.png`; tables: `embedding_projections.csv`, `embedding_subset.npz`.

Most confident test errors — nearest training neighbors (5-NN):

- Test row 18604 true C1 -> pred C0 (p=1.000); neighbor labels [0, 0, 0, 0, 0] (match true: 0/5, match pred: 5/5).
- Test row 18552 true C1 -> pred C0 (p=1.000); neighbor labels [0, 0, 0, 0, 0] (match true: 0/5, match pred: 5/5).

## 5. Calibration, Uncertainty, ROC/PR

- Per-class ROC AUC: C0=0.9915, C1=0.9731, C2=0.9983, C3=0.9953
- Per-class PR average precision: C0=0.9984, C1=0.8825, C2=0.9896, C3=0.8901
- Top-label ECE before calibration: **0.0065**; after validation-fitted temperature scaling (T=1.527): **0.0020**.
- NLL before: 0.0671; after temperature scaling: 0.0560.
- Classwise ECE before: C0=0.0069, C1=0.0046, C2=0.0036, C3=0.0020
- Classwise ECE after: C0=0.0049, C1=0.0029, C2=0.0024, C3=0.0016
- Brier score per class before: C0=0.0104, C1=0.0071, C2=0.0046, C3=0.0023
- Error-detection AUC using inter-model disagreement: 0.9193073140639059 (higher = disagreement flags errors).
- Accuracy at 90% confidence coverage: 0.9972.

Figures: `fig_roc_pr_curves.png`, `fig_calibration_reliability.png`, `fig_confidence_histogram.png`, `fig_risk_coverage.png`, `fig_ensemble_disagreement.png`. Per-beat uncertainty table: `test_uncertainty.csv`.

