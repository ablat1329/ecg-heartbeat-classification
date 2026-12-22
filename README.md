# Heartbeat / ECG Signal Classification Project

ECG heartbeat classification project: original exploratory coursework, a final CPU-trained 1D CNN ensemble, a Streamlit demo, interpretability/SHAP analyses, and an LLM prompting/retrieval pilot.

- **Authors (reports):** Mahdieh Ghadirzadeh, Adili Abulaitijiang, Darwin Oca
- **Consolidated:** 2026-12-19 into one project folder; local/absolute paths were normalized.
- **Public-repo scope:** final pipeline + documentation + curated outputs. Elementary original code (`HeartBeat_*.py`, `test*.py`) and exploratory notebooks are retained locally but omitted from the public repo (see `GITHUB_UPLOAD_GUIDE.md`).

![SmallCNN architecture](docs/figures/cnn_architecture_smallcnn.png)

*Final deployed model: probability-averaged ensemble of two compact 1D CNNs (`full_os10` + `full_os15`, 42,388 parameters each) operating on raw 187-sample beats.*

---

## Project Overview

The project classifies ECG heartbeat signals using classical machine learning and deep learning.

- **Datasets:** MIT-BIH Arrhythmia Dataset (Kaggle 187-sample heartbeat CSVs) is the classification benchmark; PTB Diagnostic ECG CSVs were loaded only during original exploratory EDA. Raw CSVs are not committed (see `data/README.md`).
- **MIT-BIH counts:** **109,446** beats total (87,554 official train + 21,892 official test) across 5 classes (0–4); **101,407 / 81,123 / 20,284** when class 4 is excluded for the 4-class task.
- **Important split note:** the original scripts concatenated official train+test and made their own stratified 80/20 split (81,125 / 20,282). The final CNN and LLM full-test evaluations use the **official split** (81,123 train / 20,284 test, class 4 excluded); metrics from the two protocols are not directly comparable.
- **Classes:**
  - 0 – Normal (majority, ~83% of combined MIT-BIH data)
  - 1 – Supraventricular ectopic (SVEB)
  - 2 – Ventricular ectopic (VEB)
  - 3 – Fusion (~0.7–1%)
  - 4 – Unknown / unclassifiable (Q; excluded from 4-class modelling)
- **Main challenge:** severe class imbalance, addressed with resampling (SMOTE, ADASYN, RandomOverSampler, ClusterCentroids, RandomUnderSampler, BorderlineSMOTE, KMeansSMOTE, SVMSMOTE), class weighting, or wavelet denoising in early experiments.

### Dataset splits at a glance

| Protocol | Normal | SVEB | VEB | Fusion | Q | Total | Used by |
|---|---:|---:|---:|---:|---:|---:|---|
| Official 5-class train | 72,471 | 2,223 | 5,788 | 641 | 6,431 | 87,554 | 5-class CNN (`--include-class4`) |
| Official 5-class test | 18,118 | 556 | 1,448 | 162 | 1,608 | 21,892 | 5-class CNN evaluation |
| Official 4-class train | 72,471 | 2,223 | 5,788 | 641 | — | 81,123 | 4-class CNN train/val + LLM retrieval bank |
| Official 4-class test | 18,118 | 556 | 1,448 | 162 | — | **20,284** | 4-class CNN + actual LLM full-test run |
| Original code's combined re-split (4-class) | 90,589 | 2,779 | 7,236 | 803 | — | 101,407 | elementary / historical only (train 81,125 / test 20,282) |

### Original exploratory phase (historical)

*These early results used the original mixed train+test re-split protocol; they are not directly comparable to the final official-split CNN/LLM results.*

- **Classical ML:** KNN, SVC/SVM, RandomForest, LogisticRegression, DecisionTree, combined with multiple resampling strategies. Best result reported: **RandomForest + SMOTE** (accuracy 0.98, Class 3 F1 improved from 0.73 to 0.81).
- **Dimensionality reduction:** PCA (slight drop, 53.7% variance in first 2 components) and LDA (significant drop) were tested but not kept.
- **Deep learning:** DNN, CNN, LSTM, and a hybrid CNN-LSTM + ADASYN architecture; wavelet denoising was also explored.
- **Explainability / visualisation:** T-SNE, PCA, correlation heatmaps, SHAP analysis with XGBoost (global summary, per-class plots, waterfall plots).

---

## Folder Structure (public repo)

```
heartbeat-project/
├── README.md
├── CODE_AUDIT.md
├── GITHUB_UPLOAD_GUIDE.md
├── .gitignore
├── requirements.txt
├── code/                    # final CNN pipeline scripts only
├── deploy/                  # Streamlit app + bundled final CNN checkpoints
├── docs/                    # research/audit/interpretability docs + figures
├── llm_solution/            # LLM prompting/retrieval pilot (v1–v7 offline proposal)
├── solution_outputs/        # curated metrics, reports, predictions, figures
├── images/                  # figures used by reports/notebooks
├── reproduced_figures/      # reproduced EDA figures
├── data/README.md           # raw CSVs NOT committed; download instructions
└── external_sources/README.md  # provenance only; third-party files not committed
```

**Omitted from the public repo** (ignored by `.gitignore`; see `GITHUB_UPLOAD_GUIDE.md`):
`/data/*.csv`, `/external_sources/*` (except README), `/models/`,
`/solution_outputs/cache/`, LLM raw full-test logs, elementary original scripts
(`code/HeartBeat_*.py`, `test*.py`), `/notebooks/`, and `/reports/` (local-only for now).
They remain available locally.

### `data/` — input datasets (download separately, not committed)

| File | Size | Description |
|---|---|---|
| `mitbih_train.csv` | ~392 MB | MIT-BIH Arrhythmia training set (187 features + label, no header) |
| `mitbih_test.csv` | ~98 MB | MIT-BIH Arrhythmia test set |
| `ptbdb_normal.csv` | ~18 MB | PTB Diagnostic ECG normal beats (EDA only) |
| `ptbdb_abnormal.csv` | ~47 MB | PTB Diagnostic ECG abnormal beats (EDA only) |

See `data/README.md` for sources, checksums, exact class counts and the no-patient-ID caveat.

### `models/` — excluded legacy artifacts

The root `models/` folder contains old large joblib artifacts (`explainer.joblib` ~6 MB; `shap_values_ytest.joblib` ~320 MB) and is **not committed**. The final deployable CNN checkpoints are small and live in `deploy/models/` (`full_os10.pt`, `full_os15.pt`, ~0.17 MB each).

### `code/` — final pipeline scripts

| File | Description |
|---|---|
| `ecg_deep_solution.py` | Main deep-learning solution: compact 1D CNN (`smallcnn` / residual variants), class-weighted CE / focal loss, oversampling, alignment/derivatives/augmentation options, early stopping; writes metrics/plots/checkpoints to `solution_outputs/runs/<tag>/`. |
| `ecg_ensemble_eval.py` | Averages probabilities across saved checkpoints; validation/test evaluation, optional validation-only class multipliers, prediction CSV export. |
| `ecg_dl_predict.py` | Standalone checkpoint inference on any 187-sample CSV; per-class probabilities + report. |
| `ecg_shap_analysis.py` | Gradient SHAP analysis for the final 2-model ensemble. |
| `ecg_interpretability_extra.py` | Grad-CAM, Integrated Gradients/SmoothGrad, occlusion/ablation/deletion-insertion, embeddings/prototypes, calibration/uncertainty. |
| `train_sample_evolution.py` | Reproduces a training run while recording per-epoch logits/probabilities for a demo sample. |
| `plot_cnn_architecture.py` | Generates the SmallCNN architecture diagram (`docs/figures/cnn_architecture_smallcnn.png` / `.pdf`). |

Elementary original scripts (`HeartBeat_Darwin.py`, `HeartBeat_Adili.py`, old Streamlit prototypes, `test*.py`) are omitted from the public repo; see `CODE_AUDIT.md` and `GITHUB_UPLOAD_GUIDE.md`.

### `notebooks/` — omitted from public repo

The original exploratory notebooks (`load_data_firstLook.ipynb`, `svm_0.ipynb`, `knn_0*.ipynb`, `LSTM.CNN.ipynb`, `SHAP_analysis_Xgboost.ipynb`, scratch notebooks) are retained locally but omitted from the public repo, along with the original scripts, to avoid mixing the historical mixed-split protocol with the final official-split results. See `CODE_AUDIT.md` for the audit and reproduced EDA figures.

### `images/` — figures

`DataVis_ECG.png`, `Picture1_classimbalance.png`, `Figure2_normalclass.png`, `Figure3_class2.png`, `confusion_matrix_xgb.png`, `figure5_tsne_projection.png`, `figure6_shap_summary.png`, `figure7_shap_class0.png`, `figure8_shap_class3.png`, `figure9_waterfall_class0.png`, `figure10_waterfall_class3.png`, `cnn.png`, `dnn_model.png`, `cnn_lstm_summary.png`.

### `reports/` — local-only for now (not in public repo)

The original Phase 1/Phase 2 reports, DOCX/PPTX/PDF files (~8 MB) are retained
locally but **omitted from the public repo for now** (ignored by `.gitignore`;
see `GITHUB_UPLOAD_GUIDE.md`). Public documentation lives in `docs/` and
`llm_solution/`.

---

## New Deep-Learning Solution (Added 2026-12-19)

A new CPU-trainable deep-learning solution for the imbalanced 4-class heartbeat task was developed and iteratively evaluated. Full reasoning, literature review, experiments, and results are documented in:

- **`docs\DEEP_LEARNING_SOLUTION.md`** — research + audit log (literature, design choices, all experiment rounds, final metrics, limitations including the intra-patient split caveat).
- **`CODE_AUDIT.md`** — audit of the original project code/notebooks/Streamlit apps and reproduced figures.

**New scripts**
- `code\ecg_deep_solution.py` — main solution: compact 1D CNN (`smallcnn` / residual variants), peak alignment options, derivative channels, class-weighted CE / focal loss, random oversampling, augmentation, validation-driven early stopping; writes metrics, reports, curves, confusion matrix and `model.pt` under `solution_outputs\runs\<tag>\`.
- `code\ecg_ensemble_eval.py` — averages probabilities of multiple saved checkpoints; evaluates validation/test; optional class-multiplier tuning (validation only) and prediction CSV export.
- `code\ecg_dl_predict.py` — standalone classifier for any checkpoint + input CSV (`final_predictions.csv`-style output with per-class probabilities and report).

**Outputs**
- `solution_outputs\runs\<tag>\` — per-run `metrics.json`, `report.txt`, `history.csv`, `training_curves.png`, `confusion_matrix.png`, `model.pt`.
- `solution_outputs\ensemble\` — ensemble validation/test metrics and predictions.
- `solution_outputs\figures\round1_summary.png` — Round 1 comparison chart.
- `solution_outputs\cache\` — cached `.npy` versions of the CSV datasets for faster reruns.
- `reproduced_figures\` — non-destructive reproduced EDA figures (existing `images\` untouched).

- `solution_outputs\shap\final_ensemble_shap\` — Gradient SHAP analysis on the final 2-model ensemble (values, report, per-class beeswarm/bar plots, temporal attribution profiles, single-beat explanations, waterfall/heatmap, error example).
- `solution_outputs\interpretability\final_ensemble_interp\` — extra interpretability suite: 1D Grad-CAM, Integrated Gradients/SmoothGrad, sliding-window occlusion + region ablation + deletion/insertion faithfulness, UMAP/t-SNE/PCA embedding projections + prototypes/nearest-neighbor error analysis, ROC/PR curves, calibration (ECE, Brier, temperature scaling), confidence/risk-coverage and ensemble-disagreement uncertainty. Written report: `docs\INTERPRETABILITY.md`.

**Final model summary (validation-selected, evaluated once on official test):**
- Final model: probability-averaged ensemble of `full_os10` + `full_os15` (compact 1D CNN, CE + fourth-root inverse-frequency class weights, random oversampling of minority classes 0.10/0.15, raw 187-sample waveforms, seed-42 stratified 90/10 split, early stopping).
- Validation: macro-F1 **0.9214**, accuracy **98.83%**, balanced accuracy 0.9189.
- Official test (20,284 beats): macro-F1 **0.9059**, accuracy **98.54%**, balanced accuracy 0.8964, weighted F1 0.9851, macro OVR AUC 0.9895.
  - Normal P/R/F1 0.992/0.994/0.993; SVEB 0.880/0.793/0.834; VEB 0.961/0.965/0.963; Fusion 0.833/0.833/0.833.
- Predictions: `solution_outputs\ensemble\final_ensemble\predictions.csv` (20,284 rows with probabilities).
- Checkpoints: `solution_outputs\runs\full_os10\model.pt`, `solution_outputs\runs\full_os15\model.pt` (best-validation weights + metadata).
- SHAP: `solution_outputs\shap\final_ensemble_shap\` — strong early-QRS attributions (t0–t20) across classes; Fusion additionally shows a distinct mid-beat cluster around t86–t90.
- **5-class apples-to-apples check:** the same recipe was also run with `--include-class4` (classes 0–4, 21,892-beat test set); the 2-model ensemble reached **98.70% accuracy / 0.9309 macro-F1 / 0.9193 balanced accuracy / 0.9937 AUC** (`runs\full5_os10`, `runs\full5_os15`, `ensemble\final5_ensemble\predictions.csv`), slightly above the closest PeerJ CS-4139 reported 5-class result (98.67% / 0.9254) with ~5.2× fewer parameters. Details: `docs\EXTERNAL_REVIEW.md`.
- Full details, research, iteration log, and limitations: `docs\DEEP_LEARNING_SOLUTION.md`.
- Extra interpretability: `docs\INTERPRETABILITY.md`; SHAP: `solution_outputs\shap\final_ensemble_shap\`; extra interpretability outputs: `solution_outputs\interpretability\final_ensemble_interp\`.
- CNN architecture diagram: `docs\figures\cnn_architecture_smallcnn.png` / `.pdf` (generator: `code\plot_cnn_architecture.py`; copy in `deploy\model_architecture.png`).
- **Hugging Face / Streamlit deployment folder:** `deploy\` — Streamlit app `app.py`, standalone `inference.py`, bundled checkpoints in `models\`, `sample_beats.csv`, `requirements.txt`, model-card `README.md` (with Space front matter) and `DEPLOYMENT.md`.
- **External sources & comparison:** `docs\EXTERNAL_REVIEW.md` and `external_sources\` — downloaded PeerJ CS-4139 code + notes + smoke test, Zenodo dataset checksum verification, independent Applied Sciences 2026 reimplementation (`external_sources\applsci_2026\`), and full PhysioNet MIT-BIH archive.
- **Learning material — Logits, Softmax & SHAP in plain language:** `docs\LOGITS_AND_SHAP_EXPLAINED.md` (with figure `docs\figures\logits_shap_lesson.png`), using real numbers from the deployed ECG model; HTML alternative: `docs\LOGITS_AND_SHAP_EXPLAINED.html`.
- **LLM ECG classification pilot (separate folder):** `llm_solution\README.md` — 160 blind balanced beats classified by `opencode-go/deepseek-v4.1-flash`: original prompt 48.75% accuracy / 0.500 macro-F1; v2 60.00% / 0.596; text-only v3 63.75% / 0.632; summary-retrieval v4 81.25% / 0.812; dual-retrieval v5 88.12% / 0.881; waveform-authoritative v6 **90.62% / 0.907 macro-F1** vs CNN 88.75% / 0.888 on the same beats. Important: v4-v6 are retrieval-augmented, not pure LLM reasoning; raw-waveform retrieval alone reaches 90.0% and nearest-neighbor distances are near zero (train/test near-duplicate beats), so v6 is not evidence of patient-level generalization. **On the full 4-class test set (20,284 beats), the actual LLM full run (882 calls, 20,284 valid) gets 92.16% accuracy / 86.69% balanced accuracy / 0.7078 macro-F1 (v6 exact rule 92.07% / 86.56% / 0.7049) vs CNN 98.54% / 89.64% / 0.9059; the pilot win over CNN was a balanced-sampling artifact.** Full reports and prompts: `llm_solution\results\` ... `results_v6\`, `results_fulltest_v6\`, `results_fulltest_v6_llm\`, `PROMPT_AND_ERROR_ANALYSIS.md`, `PROMPT_V2_REPORT.md`, `PROMPT_V3_AUDIT_REPORT.md`, `PROMPT_V4_REPORT.md`, `PROMPT_V5_V6_REPORT.md`, `FULLTEST_V6_REPORT.md`. **v7 Normal-guard proposal is documented offline only (no v7 LLM calls): `llm_solution\V7_NORMAL_GUARD_PROPOSAL.md`, `results_v7_offline\`.**
- **Code audit (original project):** `CODE_AUDIT.md`; reproduced EDA figures: `reproduced_figures\`.

![LLM prompt progression on the 160-beat balanced pilot](llm_solution/results_v6/v1_to_v6_vs_baselines.png)

*LLM prompt revisions v1–v6 vs CNN on the 160-beat balanced pilot (v6's 90.62% pilot score was a balanced-sampling/retrieval artifact, not patient-level generalization).*

![Full 4-class test: actual LLM v6 vs CNN](llm_solution/results_fulltest_v6_llm/fulltest_llm_vs_cnn.png)

*Full 20,284-beat official 4-class test: actual LLM v6 run vs CNN (macro-F1 0.7078 vs 0.9059).*

---

## Path / History Notes

The original exploratory scripts used hardcoded local paths from an earlier coursework machine and relative `images/` / joblib paths. During consolidation these were normalized to project-relative `data/`, `images/` and `models/` paths; original timestamps were restored on patched files. The elementary original scripts/notebooks (including a mixed train+test re-split protocol) are retained locally but omitted from the public repo — see `CODE_AUDIT.md` and `GITHUB_UPLOAD_GUIDE.md`.

---

## How to Run

From the repository root:

```powershell
pip install -r deploy/requirements.txt
streamlit run deploy/app.py
```

Standalone inference on the bundled demo beats:

```powershell
python deploy/inference.py --input deploy/sample_beats.csv --output predictions.csv
```

Full CNN training/experiment commands and outputs are documented in `docs/DEEP_LEARNING_SOLUTION.md`. Raw input CSVs must be downloaded first (see `data/README.md`).

**Dependencies:** see `requirements.txt` and `deploy/requirements.txt`.

---

## Verification Performed

- SHA-256 hashes of copied data/model/image originals were checked during consolidation; local joblib artifacts load successfully.
- Final deploy checkpoints and test metrics are documented in `docs/DEEP_LEARNING_SOLUTION.md`, `FULLTEST_V6_REPORT.md` and `deploy/README.md`.
- File timestamps preserved for patched original files; original exploratory code/notebooks remain local and are ignored by `.gitignore`.
