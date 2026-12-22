# SHAP analysis — final_ensemble_shap

- Models: full_os10, full_os15
- Explainer: shap.GradientExplainer (expected gradients on model logits)
- Explained beats: 480 (class-balanced sample from official test: {'0': 120, '1': 120, '2': 120, '3': 120})
- Background training beats: 80; nsamples: 30
- Accuracy on the class-balanced explained sample: 0.9104 (not comparable to full test accuracy)

## Top-15 influential time indices per class (mean |SHAP|)
- Class 0 (Normal): t3 (1.4304), t0 (1.0121), t4 (0.8974), t13 (0.7490), t2 (0.7403), t17 (0.7376), t5 (0.7234), t9 (0.7027), t16 (0.7002), t6 (0.6869), t12 (0.6786), t20 (0.6656), t8 (0.6558), t22 (0.6453), t18 (0.6308)
- Class 1 (Supraventricular ectopic): t3 (1.6088), t2 (1.5872), t4 (1.1432), t16 (0.9682), t5 (0.9307), t8 (0.9193), t1 (0.9074), t10 (0.8837), t6 (0.8766), t11 (0.8593), t15 (0.8445), t17 (0.8224), t24 (0.8010), t13 (0.7944), t9 (0.7867)
- Class 2 (Ventricular ectopic): t2 (2.1624), t3 (1.5583), t4 (1.3599), t0 (1.0639), t1 (1.0079), t10 (0.9135), t6 (0.8952), t5 (0.8459), t13 (0.8059), t7 (0.7919), t19 (0.7546), t11 (0.7478), t15 (0.7462), t9 (0.7274), t12 (0.7236)
- Class 3 (Fusion): t3 (3.0438), t5 (1.6306), t2 (1.5088), t4 (1.4695), t1 (1.3287), t6 (1.1322), t9 (1.0621), t20 (1.0504), t86 (1.0418), t88 (1.0275), t16 (1.0204), t87 (0.9959), t89 (0.9724), t90 (0.9536), t12 (0.9453)

## Share of attribution by temporal region

| Class | Early 0–45 | Middle 46–120 | Late 121–186 |
|---|---:|---:|---:|
| 0 (Normal) | 41.1% | 43.0% | 15.9% |
| 1 (Supraventricular ectopic) | 37.2% | 46.5% | 16.3% |
| 2 (Ventricular ectopic) | 44.1% | 40.0% | 16.0% |
| 3 (Fusion) | 34.2% | 46.7% | 19.2% |

## Files

- `shap_values.npz` — sampled beats, SHAP values (n, 187, 4), probabilities, predicted/true labels, base logits
- `top_features_by_class.csv` — full ranking of 187 time indices per class
- `fig_shap_beeswarm_class{0..3}.png` — per-class beeswarm plots
- `fig_shap_bar_4classes.png` — 2×2 bar summary
- `fig_mean_abs_shap_by_class.png` — temporal attribution profiles
- `fig_top_features.png` — overall top-15 indices
- `fig_single_beat_class{0..3}.png` — representative beat waveforms + SHAP bars
- `fig_misclassified_example.png` — most confident error (if any)
- `fig_shap_heatmap_class3_example.png` — SHAP heatmap for a Fusion beat
- `fig_waterfall_class0.png`, `fig_waterfall_class3.png` — local waterfall explanations
