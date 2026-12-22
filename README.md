# ECG Heartbeat Classification

End-to-end ECG heartbeat classification on 187-sample MIT-BIH beats: a final CPU-trained 1D CNN ensemble (4-class and 5-class), a Streamlit demo, SHAP/interpretability analyses, and an LLM prompting/retrieval pilot.

**Authors:** Mahdieh Ghadirzadeh, Adili Abulaitijiang, Darwin Oca

---

## Overview

- **Final model:** probability-averaged ensemble of two compact 1D CNNs (`full_os10` + `full_os15`, **42,388 parameters each**) operating on raw 187-sample beats.
- **Training setup:** cross-entropy with fourth-root inverse-frequency class weights, random minority oversampling (ratios 0.10 / 0.15), AdamW, early stopping on validation macro-F1, seed-42 90/10 stratified split of the official training data.
- **Explainability:** SHAP, Grad-CAM, Integrated Gradients/SmoothGrad, occlusion/region ablation, deletion/insertion curves, embeddings/prototypes, calibration and uncertainty.
- **Demo:** Streamlit app with bundled checkpoints and per-beat SHAP explanations in [`deploy/`](deploy/).
- **LLM study:** prompt-only v1–v3, retrieval-augmented v4–v6, an actual full 20,284-beat LLM run, and an offline v7 proposal.

## Results

| Method | Test set | Accuracy | Macro-F1 |
|---|---|---:|---:|
| **Final 4-class CNN ensemble** | official 4-class test, **20,284** beats | **98.54%** | **0.9059** |
| 5-class CNN ensemble (`--include-class4`) | official 5-class test, 21,892 beats | 98.70% | 0.9309 |
| LLM v6 full run (actual, 882 calls) | same 20,284 beats | 92.16% | 0.7078 |
| Best text-only LLM prompt, v3 | 160-beat balanced pilot | 63.75% | 0.6323 |

4-class CNN ensemble: balanced accuracy **0.8964**, weighted F1 **0.9851**, macro OVR AUC **0.9895**. Per-class F1: Normal **0.993**, SVEB **0.834**, VEB **0.963**, Fusion **0.833**.

The v4–v6 LLM variants are retrieval-augmented, not pure LLM reasoning; the actual v6 full-test run does **not** beat the CNN. The 160-beat pilot win was a balanced-sampling artifact. v7 is an offline Normal-guard proposal with **no LLM run**.

## Dataset

Official Kaggle MIT-BIH-derived heartbeat CSVs: 187 normalized amplitude samples + one integer label (0 Normal, 1 SVEB, 2 VEB, 3 Fusion, 4 Q/unknown).

| Split | Normal | SVEB | VEB | Fusion | Q | 5-class total | 4-class total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 72,471 | 2,223 | 5,788 | 641 | 6,431 | 87,554 | 81,123 |
| Test | 18,118 | 556 | 1,448 | 162 | 1,608 | 21,892 | **20,284** |
| Total | 90,589 | 2,779 | 7,236 | 803 | 8,039 | 109,446 | 101,407 |

The raw CSVs are **not committed** (size and source licensing). Download instructions, checksums and class counts are in [`data/README.md`](data/README.md). All final CNN and LLM metrics use the official split; the original exploratory scripts used a mixed train+test re-split and are not directly comparable.

## Model

![SmallCNN architecture](docs/figures/cnn_architecture_smallcnn.png)

`SmallCNN`: `Conv1D(16,k7)+BN+ReLU → MaxPool → Conv1D(32,k5)+BN+ReLU → MaxPool → Conv1D(64,k3)+BN+ReLU → Conv1D(64,k3)+BN+ReLU → MaxPool → Conv1D(64,k3)+BN+ReLU → GlobalAvgPool ⊕ GlobalMaxPool → Dense(64) → Dense(4) → Softmax`.

Final checkpoints are bundled in [`deploy/models/`](deploy/models/) (`full_os10.pt`, `full_os15.pt`); predictions and metrics are in [`solution_outputs/ensemble/`](solution_outputs/ensemble/).

## Repository Structure

```text
code/                    final CNN training, ensemble evaluation, inference, SHAP and interpretability scripts
deploy/                  Streamlit app, standalone inference, bundled checkpoints, demo beats
docs/                    research log, external review, interpretability, logits/SHAP guide
llm_solution/            LLM prompting/retrieval study: reports, scripts, curated results, v7 offline proposal
solution_outputs/        curated metrics, predictions, training curves, SHAP and interpretability outputs
data/README.md           dataset download, checksums and counts
external_sources/README.md  provenance for external papers/code/data
CODE_AUDIT.md            audit of the original project code
GITHUB_UPLOAD_GUIDE.md   repository conventions and excluded artefacts
```

## Getting Started

```powershell
pip install -r deploy/requirements.txt
streamlit run deploy/app.py
```

Standalone inference on the bundled demo beats:

```powershell
python deploy/inference.py --input deploy/sample_beats.csv --output predictions.csv
```

Training and experiment commands are documented in [`docs/DEEP_LEARNING_SOLUTION.md`](docs/DEEP_LEARNING_SOLUTION.md). The main training entry point is `code/ecg_deep_solution.py`.

## Interpretability

The pipeline includes:

- **Gradient SHAP** — per-class attributions, temporal profiles, single-beat explanations and waterfall/heatmap plots (`solution_outputs/shap/final_ensemble_shap/`).
- **Extra suite** — 1D Grad-CAM, Integrated Gradients/SmoothGrad, sliding-window occlusion, deletion/insertion faithfulness, UMAP/t-SNE/PCA embeddings, prototypes/nearest-neighbor error analysis, ROC/PR curves, calibration (ECE, Brier) and uncertainty (`solution_outputs/interpretability/final_ensemble_interp/`).

Details: [`docs/INTERPRETABILITY.md`](docs/INTERPRETABILITY.md).

## LLM Study

The [`llm_solution/`](llm_solution/) folder contains the prompting/retrieval study on the same 4-class task:

- **Prompt-only v1–v3** (160-beat balanced pilot): 48.75% → 60.00% → **63.75%** accuracy; macro-F1 **0.4998 → 0.5958 → 0.6323** vs CNN 88.75% / 0.8877 on the same beats.
- **Retrieval-augmented v4–v6** (training-only nearest-neighbor context): 81.25% → 88.12% → **90.62%** on the same pilot; still retrieval, not LLM ECG reasoning.
- **Actual full-test run (v6):** 20,284/20,284 predictions in 882 calls, **92.16% accuracy / 0.7078 macro-F1** vs CNN **98.54% / 0.9059**.
- **v7 proposal:** Normal-protective guard; offline projection only (94.46% accuracy / 0.7618 macro-F1), no v7 LLM calls.

![Actual LLM v6 vs CNN on full test](llm_solution/results_fulltest_v6_llm/fulltest_llm_vs_cnn.png)

Reports: [`llm_solution/README.md`](llm_solution/README.md), [`llm_solution/FULLTEST_V6_REPORT.md`](llm_solution/FULLTEST_V6_REPORT.md), [`llm_solution/V7_NORMAL_GUARD_PROPOSAL.md`](llm_solution/V7_NORMAL_GUARD_PROPOSAL.md).

## Limitations

- **Benchmark-only, beat-level results.** The CSVs contain no patient/record IDs, and train/test share near-duplicate MIT-BIH beats; results are optimistic for unseen patients and are **not validated for clinical use**.
- The 4-class task excludes class 4 (unknown/paced).
- LLM v4–v6 are retrieval systems wrapped by an LLM; v7 has not been run through the LLM.
- Raw data, third-party downloads, large legacy model files, caches and full LLM raw logs are excluded from the repo; see [`GITHUB_UPLOAD_GUIDE.md`](GITHUB_UPLOAD_GUIDE.md).

## Documentation

- [Deep-learning solution and experiment log](docs/DEEP_LEARNING_SOLUTION.md)
- [Interpretability and SHAP](docs/INTERPRETABILITY.md)
- [External paper/code comparison](docs/EXTERNAL_REVIEW.md)
- [Logits, softmax and SHAP in plain language](docs/LOGITS_AND_SHAP_EXPLAINED.md)
- [Code audit](CODE_AUDIT.md)
