---
title: ECG Heartbeat Classifier
emoji: 🫀
colorFrom: red
colorTo: blue
sdk: streamlit
sdk_version: 1.37.1
app_file: app.py
pinned: false
---

# 🫀 ECG Heartbeat Classifier — 1D CNN Ensemble

Streamlit demo that classifies 187-sample ECG heartbeat beats into four classes:

| Class | Name |
|---:|---|
| 0 | Normal |
| 1 | Supraventricular ectopic (SVEB) |
| 2 | Ventricular ectopic (VEB) |
| 3 | Fusion |

Class 4 (Unknown/unclassifiable) is excluded, matching the original project's 4-class modelling reports.

![SmallCNN architecture](model_architecture.png)

## Model

- **Architecture:** `SmallCNN` — compact 1D CNN, **42,388 parameters** per model:
  `Conv1D(16,k7)+BN+ReLU → MaxPool(2) → Conv1D(32,k5)+BN+ReLU → MaxPool(2) → Conv1D(64,k3)+BN+ReLU → Conv1D(64,k3)+BN+ReLU → MaxPool(2) → Conv1D(64,k3)+BN+ReLU → GlobalAvgPool ⊕ GlobalMaxPool → Dense(64) → Dense(4) → Softmax`.
- **Final solution:** probability-averaged **ensemble** of two SmallCNN checkpoints (`full_os10` + `full_os15`), both trained on the same seed-42 90/10 stratified split; they differ only in random minority oversampling ratio (0.10 vs 0.15).
- **Training:** raw 187-sample normalized waveforms (no peak alignment/scaling/derivatives — tested and rejected), cross-entropy with fourth-root inverse-frequency class weights, AdamW (`lr=1e-3`, `wd=1e-4`), batch 256, 25-epoch cap, ReduceLROnPlateau, early stopping on validation macro-F1.
- **Data:** Kaggle MIT-BIH-derived heartbeat CSVs (`mitbih_train.csv` 87,554 rows; `mitbih_test.csv` 21,892 rows; 187 samples + label). Same data as Zenodo record 16921246 (verified MD5-identical to our local CSVs).

## Test performance (official Kaggle test set, 4-class subset = 20,284 beats)

| Metric | Validation (8,113) | Official test (20,284) |
|---|---:|---:|
| Accuracy | 0.9883 | **0.9854** |
| Balanced accuracy | 0.9189 | **0.8964** |
| Macro-F1 | 0.9214 | **0.9059** |
| Weighted F1 | — | 0.9851 |
| Macro OVR AUC | 0.9938 | 0.9895 |

Per-class test F1: Normal 0.993, SVEB 0.834, VEB 0.963, Fusion 0.833 (recalls: 99.4%, 79.3%, 96.5%, 83.3%).

## How to use the app

1. Upload a CSV with **187 columns** per row (ECG samples) or **188 columns** where the last column is the true label.
2. Optionally tick **Use bundled sample_beats.csv** (34 sample beats: 8 each of classes 0–3 and 2 excluded class-4 beats) to try the demo immediately.
3. Choose the ensemble or a single model in the sidebar.
4. View metrics (if labels are present), predicted class distribution, per-beat probabilities, and download the full predictions CSV.
5. View **SHAP explanation (per beat)**: for files with ≤100 beats an automatic table shows each beat's top SHAP index/value, direction and early/middle/late attribution shares, plus a downloadable `.npz` with full `(n, 187, 4)` logit-space SHAP values; a mean |SHAP| line chart summarizes the analyzed beats.
6. Inspect any individual beat's waveform, class probabilities, full SHAP bar chart for the predicted class, top-10 contributing indices, all-class SHAP values and per-beat SHAP CSV download. For larger files (>100 beats), SHAP is computed on demand for the inspected beat.

SHAP method: `shap.GradientExplainer` (expected gradients on model logits), averaged over the selected ensemble member(s), with a bundled background set of 80 class-balanced training beats (`shap_background.npy`), `nsamples=25`. Values are in logit space (positive pushes the class logit up, negative opposes it).

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `inference.py` | Standalone model loading / preprocessing / inference / metrics (also usable as CLI) |
| `models/full_os10.pt`, `models/full_os15.pt` | Best-validation checkpoints (~178 KB each) |
| `sample_beats.csv` | Bundled demo beats |
| `shap_background.npy` | 80 class-balanced training beats used as GradientExplainer background (80 × 187) |
| `model_architecture.png` | Architecture diagram |
| `requirements.txt` | Python dependencies |
| `DEPLOYMENT.md` | Local run + Hugging Face Spaces deployment instructions |

## ⚠️ Limitations — research demo only

- **Not a medical device / not for clinical decisions.**
- The public Kaggle dataset has **no patient IDs**; the split is beat-wise (intra-patient-like), so these metrics are benchmark-specific and likely optimistic for unseen patients. True clinical evaluation requires raw MIT-BIH records with patient-independent splitting (DS1/DS2) and external validation.
- Only 4 of 5 AAMI classes are modelled (class 4 Unknown excluded); model always outputs one of classes 0–3.
- The model operates on already-segmented single beats (187 samples); it does not detect beats from continuous ECG or use RR-interval features.
- Trained on 8 CPU cores; no external cohort tested.

## Attribution / data source

- Dataset: [Kaggle — ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) (Kachuee, Fazeli & Sarrafzadeh, 2018, arXiv:1805.00794).
- Project research, SHAP and interpretability documentation are in the parent project (`docs/DEEP_LEARNING_SOLUTION.md`, `docs/INTERPRETABILITY.md`).
