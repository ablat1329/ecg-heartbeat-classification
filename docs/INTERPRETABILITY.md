# Extra Interpretability Analysis — Final ECG Deep-Learning Ensemble

**Date:** 2026-12-19  
**Models explained:** `full_os10` + `full_os15` (probability-averaged ensemble; final model)  
**Script:** `code\ecg_interpretability_extra.py`  
**Outputs:** `solution_outputs\interpretability\final_ensemble_interp\`  
**Full machine-readable report:** `solution_outputs\interpretability\final_ensemble_interp\report.md` and `summary.json`

All analyses are non-destructive; existing figures/models were not modified. The 480-beat class-balanced SHAP sample (120/class from official test) was reused so all methods can be compared on the same beats.

---

## 1. Grad-CAM (1D)

**Method:** Grad-CAM from the last convolutional block (`features[7]`), normalized per beat, averaged across the two ensemble members, upsampled to 187 indices. Global profiles target the true class; examples show representative beats and the most confident error.

**Findings:**
- Mean Grad-CAM temporal profiles correlate strongly with mean |SHAP| profiles for Normal (Spearman ρ = **0.895**) and SVEB (**0.787**), moderately for VEB (**0.675**) and Fusion (**0.544**).
- Grad-CAM confirms that the ensemble concentrates on the early QRS/R-peak region across classes; for Fusion the localization is more distributed (consistent with SHAP finding mid-beat indices t86–t90 in addition to the early region).

**Figures:**
- `fig_gradcam_examples.png` — waveform + Grad-CAM overlay for representative beats of classes 0–3 and the most confident error.
- `fig_gradcam_profiles_by_class.png` — mean Grad-CAM temporal profiles with SHAP correlation.
- Arrays: `gradcam_maps.npz`.

---

## 2. Integrated Gradients & SmoothGrad

**Method:** Integrated Gradients (baseline = all-zero/flatline beat, 32 steps) and SmoothGrad (10 noisy copies, σ=0.02) for the true-class logit, averaged over the two models, then compared with SHAP.

**Findings:**

| Class | IG vs SHAP Spearman ρ | SmoothGrad vs SHAP Spearman ρ |
|---|---:|---:|
| 0 Normal | 0.661 | 0.884 |
| 1 SVEB | 0.811 | 0.457 |
| 2 VEB | 0.519 | 0.433 |
| 3 Fusion | 0.646 | 0.729 |

- All gradient-based methods agree with SHAP that the earliest time points carry the highest attribution (positive rank correlation across every class).
- Agreement is strongest for SVEB with IG (0.811) and for Normal/Fusion with SmoothGrad (0.884 / 0.729); VEB and minority classes show lower agreement between attribution families — expected because attribution magnitudes for rare, overlapping morphologies are more noise-sensitive.
- Global entry-wise |IG| vs |SHAP| Spearman ρ = 0.452 (positive but moderate; signed attributions differ more than absolute profiles).

**Figures:**
- `fig_ig_smoothgrad_vs_shap_profiles.png` — mean profile comparison per class.
- `fig_ig_smoothgrad_shap_agreement.png` — bar chart of per-class correlations.
- Arrays: `ig_smoothgrad_attributions.npz`.

---

## 3. Occlusion, Region Ablation & Deletion/Insertion Faithfulness

**Method:** Sliding-window occlusion (11-sample window, stride ≈4) zeroing each window and measuring the drop in true-class probability; region zeroing (early 0–45, R-peak region 0–20, middle 46–120, Fusion mid 80–100, late 121–186); deletion/insertion curves using SHAP-ranked features vs random ranking.

**Region ablation (zeroing the region on the 480-beat balanced sample; baseline accuracy = 0.9104):**

| Region zeroed | Accuracy after | Accuracy drop | Mean true-prob drop |
|---|---:|---:|---:|
| Early 0–45 | 0.2896 | **0.6208** | 0.5999 |
| R-peak region 0–20 | 0.4354 | 0.4750 | 0.4705 |
| Middle 46–120 | 0.6458 | 0.2646 | 0.2683 |
| Fusion mid 80–100 | 0.7354 | 0.1750 | 0.1787 |
| Late 121–186 | 0.9042 | 0.0062 | 0.0068 |

- **Causal confirmation of SHAP:** removing the first 46 samples (or even just the first 21) destroys most of the model's accuracy; the early QRS region is essential. The middle region also matters materially; the late zero-padded tail contributes almost nothing, matching its low SHAP share.
- Removing just the 80–100 segment drops accuracy from 91.0% to 73.5%, confirming the Fusion-relevant mid-beat evidence discovered by SHAP.

**Deletion / insertion faithfulness** (area under mean true-class-probability curve over k/187; lower deletion is better, higher insertion is better):

| Ranking | Mode | C0 | C1 | C2 | C3 |
|---|---|---:|---:|---:|---:|
| SHAP | deletion | 0.897 | 0.077 | 0.026 | 0.055 |
| Random | deletion | 0.950 | 0.053 | 0.053 | 0.057 |
| SHAP | insertion | 0.981 | 0.111 | 0.165 | 0.135 |
| Random | insertion | 0.972 | 0.060 | 0.060 | 0.059 |

- **Insertion strongly validates the SHAP ranking:** revealing only SHAP-top features recovers substantially more true-class probability than revealing random features for all minority classes (C1 0.111 vs 0.060; C2 0.165 vs 0.060; C3 0.135 vs 0.059) and slightly more for Normal.
- **Deletion:** SHAP ranking removes probability faster than random for Normal, VEB and Fusion (lower area), but not for SVEB (0.077 vs 0.053). Interpretation: SVEB beats are heterogeneous and sit close to the Normal decision boundary, so even arbitrary zapping of early features likely collapses SVEB probability; SHAP still identifies the right features on insertion/recovery. This nuance is reported honestly rather than claiming uniform faithfulness.

**Figures/tables:**
- `fig_occlusion_profiles.png`, `fig_deletion_insertion_curves.png`
- `occlusion_profiles.csv`, `region_ablation.csv`, `deletion_insertion_curves.csv`

---

## 4. Embedding Structure, Prototypes & Nearest-Neighbor Error Analysis

**Method:** Penultimate 64-D ReLU features from both ensemble members concatenated (128-D). Stratified test subset: 500 beats each from C0/C1/C2 and all 162 Fusion beats (n=1,662). Standardized with training-set embedding statistics. Projections: UMAP, t-SNE, PCA. Prototypes = real test beats closest to class centroids. Nearest neighbors computed against all 81,123 training embeddings.

**Findings:**
- **Silhouette score** of the 128-D embedding: **0.397** (2-D projections: UMAP 0.552, t-SNE 0.489, PCA 0.398).
- **Nearest-centroid accuracy** using training centroids: **0.8875**, close to the ensemble's subset accuracy 0.9079 — the learned embedding space is well clustered by class, with expected minority overlap.
- **Prototype beats** (real beat nearest the class centroid) look like representative morphologies for each class: Normal with sharp early QRS; VEB with wide/abnormal early complex; Fusion with distinct morphology across the beat.
- **Most confident errors:** two true-SVEB beats predicted Normal with p≈1.000; their 5 nearest training neighbors were **all Normal (0/5 match true, 5/5 match predicted)**. This shows these SVEB examples are morphologically inside the Normal manifold — the model is not making random errors, it's encountering ambiguous beats that look like the majority class. This aligns with the original project's t-SNE/SHAP observation of SVEB–Normal overlap.

**Figures/tables:**
- `fig_embedding_projections.png` — UMAP / t-SNE / PCA coloured by true class, misclassified points marked.
- `fig_embedding_prototypes.png` — prototype waveform per class.
- `fig_error_nearest_training_neighbors.png` — top-2 confident errors with their 5 nearest training beats.
- `embedding_projections.csv`, `embedding_subset.npz`.

---

## 5. Calibration, Uncertainty, ROC/PR

**Findings (official test, n=20,284):**
- **ROC AUC (one-vs-rest):** Normal 0.9915, SVEB 0.9731, VEB 0.9983, Fusion 0.9953.
- **PR average precision:** Normal 0.9984, SVEB 0.8825, VEB 0.9896, Fusion 0.8901.
- **Top-label ECE:** 0.0065 before calibration → **0.0020** after validation-fitted temperature scaling (T = 1.527); NLL 0.0671 → 0.0560. Temperature was fitted **only on the validation split**, then applied unchanged to test.
- **Class-wise ECE before:** C0 0.0069, C1 0.0046, C2 0.0036, C3 0.0020; after: C0 0.0049, C1 0.0029, C2 0.0024, C3 0.0016.
- **Brier score per class (before):** C0 0.0104, C1 0.0071, C2 0.0046, C3 0.0023.
- **Ensemble disagreement as uncertainty:** inter-model total-variation disagreement predicts errors with **AUC 0.919** — beats where the two models disagree are much more likely to be misclassified.
- **Risk–coverage:** keeping the most-confident 90% of predictions gives **99.72% accuracy** (error rate 0.28%); this supports a clinical triage use case where uncertain beats are referred for review.

**Figures/tables:**
- `fig_roc_pr_curves.png`
- `fig_calibration_reliability.png` — before/after temperature scaling
- `fig_confidence_histogram.png` — correct vs incorrect confidence distributions
- `fig_risk_coverage.png`
- `fig_ensemble_disagreement.png`
- `test_uncertainty.csv` — per-test-beat true/pred class, probabilities, confidence, entropy, ensemble disagreement, calibrated confidence.

---

## 6. Summary Takeaways

1. **Multi-method agreement:** SHAP, Grad-CAM, Integrated Gradients and SmoothGrad all put the strongest importance on the earliest waveform samples (t0–t20, R-peak/early QRS region), consistent with the region ablation showing that zeroing indices 0–20 → 0–45 costs 48–62 accuracy points.
2. **Fusion-specific mid-beat evidence:** only Fusion shows a strong secondary SHAP cluster at t86–t90; zeroing indices 80–100 causes a large accuracy drop, and Grad-CAM/SHAP agree Fusion uses broader temporal structure.
3. **Faithfulness:** insertion curves strongly validate SHAP ranking for rare classes; deletion is directionally supportive for Normal/VEB/Fusion but not for SVEB — underline that SVEB beats are intrinsically ambiguous and overlap Normal morphology.
4. **Class separability:** learned 128-D embeddings cluster classes well (nearest-centroid accuracy 88.8%) yet confident SVEB errors fall squarely in Normal clusters — interpretability and error analysis tell a consistent story.
5. **Trust/calibration:** probabilities are already very well calibrated (ECE 0.0065); validation-fitted temperature scaling improves it to 0.0020. Ensemble disagreement is a strong error flag (AUC 0.919), enabling risk–coverage triage (90% coverage → 99.72% accuracy).

**Caveats:** all explanations are computed on the beat-wise benchmark split; no patient IDs are available, so patient-level behavior cannot be assessed. SHAP/IG values are in logit space; IG baseline is the flatline (zero) beat; embedding subset is class-capped (500/class, all 162 Fusion); temperature scaling is a post-hoc calibration diagnostic, not a change to the saved model files.
