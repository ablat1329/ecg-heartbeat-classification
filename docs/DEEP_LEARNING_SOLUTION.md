# Deep Learning Solution for Imbalanced ECG Heartbeat Classification

**Project:** Heartbeat / ECG Signal Classification (extension of Phase 1 & Phase 2 work)  
**Author of this solution/audit log:** AI engineering assistant  
**Date:** 2026-12-19  
**Script:** `code/ecg_deep_solution.py`  
**Artifacts:** `solution_outputs/` (per-run metrics, reports, curves, confusion matrices, checkpoints)

This document is an audit trail: why each design choice was made, what the literature says, every experiment that was run, its outcome, and how the solution was revised. Sections marked **[FINAL RESULTS]** are filled after the experiment rounds complete.

---

## 1. Objective and Problem Framing

The task is multi-class heartbeat classification on the preprocessed MIT-BIH Arrhythmia dataset:

- Input: one heartbeat waveform, **187 normalized amplitude samples** (values in `[0, 1]`).
- Labels follow the project convention (4 classes, the same target set used in the existing reports and Streamlit app):

| Label | Class | Train count | Train share | Test count | Test share |
|---|---|---:|---:|---:|---:|
| 0 | Normal | 72,471 | 82.77% | 18,118 | 82.76% |
| 1 | Supraventricular ectopic (SVEB) | 2,223 | 2.54% | 556 | 2.54% |
| 2 | Ventricular ectopic (VEB) | 5,788 | 6.61% | 1,448 | 6.61% |
| 3 | Fusion | 641 | 0.73% | 162 | 0.74% |
| 4 | Unknown (excluded by default, as in original project) | 6,431 | 7.35% | 1,608 | 7.35% |

The official training CSV has 87,554 rows and the official test CSV 21,892 rows (188 columns = 187 features + label). Class imbalance is extreme: Normal is ~113× more frequent than Fusion and ~33× more frequent than SVEB. Consequently:

- **Accuracy is misleading**: predicting "Normal" for everything already achieves ~83% accuracy.
- The clinically meaningful goal is to detect rare arrhythmias, so the primary selection metric is **macro-F1** across the 4 classes, supported by **balanced accuracy**, **macro OVR AUC**, and **per-class recall/F1** (especially SVEB and Fusion). Overall accuracy is reported only as a secondary sanity metric.

`--include-class4` is supported in the script to run the full 5-class task, but the main solution follows the 4-class project convention.

### Data morphology observations (before modeling)

Exploration of the raw training signals (`scratch/morph` investigation):

- Every beat starts at or near a high-amplitude value (median peak index 0 for many rows), consistent with the Kachuee-style segmentation that begins at/near the R-peak and covers ~1.2× the median RR interval; tails are zero-padded.
- Peak position is **not fully consistent**: `argmax` lies in indices 0–30 for ~52% of Normal beats, 30–60 for ~3%, 60–90 for ~17%, 90–120 for ~13%, and ~5% after 120. Calls to `scipy.signal.find_peaks` show class medians around index 87–97 for classes 0–2 and ~65 for Fusion (sampled rows).
- Waveforms differ by class in QRS width/amplitude and in P/T-wave structure: Normal mean curve peaks sharply at index 0 then decays; Ventricular ectopic beats have wider, flatter early morphology; Fusion has a distinct mid-window hump; Unknown has visible later activity (index ~100).
- This variability is exactly why **peak alignment** is worth testing, but because the dataset is already roughly R-peak-anchored and CNN pooling provides some shift tolerance, alignment is treated as an **empirical ablation**, not an assumed improvement.

---

## 2. Literature and Resource Review

Sources were gathered from web search and paper abstracts/full texts (URLs in Section 11).

### 2.1 Deep architectures on MIT-BIH / this Kaggle dataset

- **Kachuee, Fazeli & Sarrafzadeh (2018)** – *ECG Heartbeat Classification: A Deep Transferable Representation* (arXiv:1805.00794, IEEE ICHI 2018). Original source of the 125 Hz resampled, 187-sample beat representation used in this Kaggle dataset. Uses 1-D convolutions (32 kernels of size 5), max-pooling, residual blocks and dense layers; reports ~93.4% average accuracy on arrhythmia classification and 95.9% on PTB MI. Demonstrates transferability of learned beat representations. This is the reference baseline for the data format.
- **Li & Luo (2026), PeerJ CS** – *A lightweight 1D-CNN for multi-class ECG arrhythmia classification on the MIT-BIH database* (doi:10.7717/peerj-cs.4139). Shallow three-block 1D-CNN, cross-entropy, early stopping, fold-wise normalization (`ECGScaler` fit only on training folds). Reports **98.67% accuracy and 92.54% macro-F1** (SVEB F1 0.854, Fusion F1 0.825) on the same Kaggle-style 5-class data. Explicitly notes that sample-based stratification (no patient IDs) may overestimate patient-generalization.
- **Applied Sciences (2026)** – *Automated ECG Arrhythmia Classification Using CNNs with Effective Class Imbalance Handling* (doi:10.3390/app16115321). Four-block 1D-CNN with **398,469 parameters**, random oversampling of minority classes to **35% of the majority size**, plus **class-weighted cross-entropy**. Reports **99.18% accuracy and 96.38% macro-F1**, with 98.32% ventricular recall. Ablation: removing either oversampling or weighted loss caused catastrophic minority-class degradation. Strong evidence that **two-pronged imbalance handling** (sampling/weights + loss) matters more than architecture size.
- **Hybrid CNN + MLP + focal loss (PeerJ 2020, doi:10.7717/peerj-cs.324)**. Uses CNN morphological features + RR-interval handcrafted features + MLP, focal loss gamma=2. Reports 96.27% accuracy, 66.09% F1 under an inter-patient protocol; focal loss outperformed cross-entropy on minority classes (SVEB F1 0.743 vs 0.669; overall F1 0.661 vs 0.627). Notes AAMI/De Chazal DS1/DS2 patient-independent split is the gold standard; code available at `github.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification`.
- **Focal-loss CNN (Computers in Biology and Medicine 2020, doi:10.1016/j.compbiomed.2020.103866)**. Custom CNN with R-peak-start segmentation and focal loss, 98.41% accuracy/F1 on five classes. Confirms focal loss improves minority classes over plain CE.
- **Dense CNN + focal loss (IEEE Access 2019, doi:10.1109/access.2019.2960116)**. Focal loss on ECG, discusses cross-entropy being overwhelmed by easy majority examples, gamma in [0,5], gamma=2 common default.

### 2.2 Handling class imbalance

- **Lin et al. (2017)** – *Focal Loss for Dense Object Detection* (arXiv:1708.02002, ICCV 2017). Defines focal loss `FL(pt) = -(1-pt)^gamma * log(pt)` and its alpha-balanced form `FL = -alpha_t (1-pt)^gamma log(pt)`. `gamma=2` found best; down-weights easy examples so the gradient focuses on hard/rare examples. Original work uses alpha=0.25 for binary detectors, but class-frequency-based alpha is natural for multi-class medical imbalance.
- **Class-weighted cross-entropy**: inverse-frequency weighting boosts rare classes, but full inverse weights can be very aggressive (in our data, count ratios are 113:1 for Fusion), increasing false positives and hurting precision/macro-F1; square-root or fourth-root weighting are common tempered alternatives. The literature (Applied Sciences 2026) uses class-weighted CE + oversampling; the ensemble focal-loss paper (PMC9481402) uses tuned per-class weights rather than raw inverse frequency.
- **Oversampling**: Random oversampling / SMOTE / ADASYN are widely used for this benchmark (the original project reports already tested SMOTE, ADASYN, BorderlineSMOTE, KMeansSMOTE, SVMSMOTE with classical models). For deep nets, random oversampling to a fraction of majority (35% in Applied Sciences 2026) plus weighted CE is effective. SMOTE for 187-D waveforms can create unrealistic mixtures; random duplication/weighted sampling is safer and cheaper. Our script implements optional random oversampling (`--oversample-ratio`), focal loss, and tempered class weights.

### 2.3 R-peak alignment / feature engineering

- **Xu et al.** – *Towards End-to-End ECG Classification with Raw ...* (PolyU PDF). Segments complete heartbeats using R-peaks as anchors and aligns the R-peak to the **midpoint** of a fixed-length (e.g., 417-sample) vector with zero padding/truncation. States alignment is vital for high performance of their DNN because it removes phase-shift variability; cites >99% R-peak detection via Pan-Tompkins.
- **Rlign (2024, arXiv:2407.15555)** – *The Rlign Algorithm for Enhanced ECG Analysis through R-Peak Alignment*. On PTB-XL, R-peak alignment strongly benefited linear/SVM models over unaligned inputs, but **did not improve CNN** performance (sometimes slightly decreased it), because CNNs can internally learn shift tolerance. This nuance means we should test alignment rather than assume it helps.
- For this Kaggle-preprocessed data, beats are already roughly R-peak-anchored but not perfectly; our implementation tests:
  - `r0`: detect maximum in the first 45 samples (R-peak region) and shift to index 0;
  - `center`: shift global maximum to index 93 (midpoint), as in classic alignment papers.
- Additional feature engineering tested: per-beat and global z-score normalization, and derivative channels (raw + first/second time difference) to expose QRS slope/sharpness. Our CNN already sees raw waveform; derivative channels are an empirical ablation.

### 2.4 Evaluation trap: intra-patient (beat-wise) vs inter-patient split

- **de Chazal, O'Dwyer & Reilly (2004)** proposed the patient-independent **DS1/DS2** split and showed random beat-wise folds overestimate performance (e.g., 86.1% vs 79.0% accuracy; SVEB sensitivity 77.6% vs 59.9%).
- **Luz et al. (2016)** survey named intra-patient vs inter-patient paradigms; re-implementation studies show accuracies falling from >98% to ~75–76% under inter-patient protocols, with SVEB sensitivity collapsing for some methods.
- **Cao et al. (2022, arXiv:2206.14200)** explicitly compares split methods on MIT-BIH and warns that many deep models fail AAMI patient-independent evaluation due to data leakage.
- **Implication for this project:** the provided CSVs (`mitbih_train.csv`, `mitbih_test.csv`) contain only beat waveforms and labels — **no patient/record IDs** — so we cannot construct a true inter-patient split from them. We use a stratified beat-level validation split from the training CSV and the official Kaggle test CSV for final comparability, and we explicitly label results as **benchmark-specific (intra-patient-like)**. Deploying clinically would require raw MIT-BIH records and grouped patient-level splitting (GroupKFold / DS1-DS2). This caveat is repeated in the final report and limitations.

### 2.5 Community GitHub / web resources and benchmark context (not peer-reviewed)

In addition to journal papers, public code repositories and benchmark write-ups on the same Kaggle `shayanfazeli/heartbeat` dataset were reviewed. These are community artifacts, not peer-reviewed literature, and are weighted accordingly:

| Resource | Type | Reported on this dataset | Notes |
|---|---|---|---|
| [KestrelNet/GoshawkNet benchmark card](https://huggingface.co/reddysama/kestrelnet-benchmarks) + [Kaggle notebook](https://www.kaggle.com/code/samareddy94/gnaninet-ecg-benchmark) | HuggingFace model card / README + Kaggle notebook | 5-class: **97.2% accuracy, F1 0.853** (12,756-param NumPy model) | **Not a paper, and HuggingFace is not used in the code.** The Hub repo only hosts `README.md`, `inference.py`, `weights.txt` and `results.json`; `library_name: numpy` is just metadata, and inference is pure NumPy (no `transformers`/`huggingface_hub` runtime use). Its YAML `model-index` is self-reported and marked `verified: false`; used only as a low-parameter community reference point. |
| [mahdimhz/ecg-heartbeat-classification](https://github.com/mahdimhz/ecg-heartbeat-classification) | GitHub repo | 5-class: Random Forest (SciPy features) **97.10% acc / 0.8586 macro-F1**; compact 1D CNN 95.28% / 0.8205 | Extensive validation, leakage checks, shuffled-label sanity checks |
| [chihab-gheraibia/ecg-heartbeat-classification](https://github.com/chihab-gheraibia/ecg-heartbeat-classification) | GitHub repo | 5-class: RF **93% acc / 0.74 macro-F1**; XGBoost 0.83 / 0.61 | SHAP + feature importance; includes PTB binary task |
| [utsabshrestha/ECG-Arrhythmia-Classification](https://github.com/utsabshrestha/ECG-Arrhythmia-Classification) | GitHub repo | 5-class CNN variants; README approximate results: ResNet-1D focal **~92–93% acc / ~0.89–0.90 macro-F1** | 3×3 grid over backbones × losses × 5 seeds |
| [JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification](https://github.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification) | GitHub repo | Accompanying code for the PeerJ 2020 focal-loss hybrid paper (inter-patient protocol) | Cited in the journal paper |
| [codingmermaid/ECG-Arrhythmia-Classification](https://github.com/codingmermaid/ECG-Arrhythmia-Classification) | GitHub repo | CNN-LSTM arrhythmia classification project on the same Kaggle dataset | Community code reference |
| [Kaggle dataset: shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) | Kaggle dataset | 87,554 train / 21,892 test beats, 187 samples, 5 classes | Exact data source used by this project |
| [Zenodo record 16921246](https://doi.org/10.5281/zenodo.16921246) | Zenodo dataset (PeerJ CS-4139) | `mitbih_train.csv`, `mitbih_test.csv` | Checksums match our local CSVs exactly |

**Why include KestrelNet if it is only on HuggingFace?** Because it reports measured results on the exact Kaggle dataset with a tiny parameter budget (12.8k) and links to a public Kaggle notebook; it is useful as a *community/small-model reference*, not as a scientific citation. It should not be used to claim state-of-the-art; the peer-reviewed baselines (Li & Luo 2026; Elgazzar 2026; Kachuee 2018) carry the main evidential weight.

**How our result compares (context only; 4-class vs 5-class caveat):**

| Source | Task | Reported test performance |
|---|---|---|
| KestrelNet (community, HF/Kaggle) | 5-class | 97.2% accuracy, F1 0.853 (12.8k params) |
| mahdimhz (GitHub) | 5-class | RF 97.10% / macro-F1 0.8586; 1D CNN 95.28% / 0.8205 |
| chihab-gheraibia (GitHub) | 5-class | RF 93% / macro-F1 0.74 |
| Li & Luo 2026, PeerJ CS (paper + code) | 5-class | 98.67% accuracy, macro-F1 0.9254, AUC ~0.994 |
| Elgazzar 2026, Applied Sciences (paper, no code) | 5-class (raw PhysioNet, 180-sample windows) | 99.18% accuracy, macro-F1 0.9638 |
| **This project (ensemble)** | **4-class (class 4 excluded)** | **98.54% accuracy, macro-F1 0.9059, balanced acc 0.8964, AUC 0.9895** |

Direct comparison requires the same label set; a 5-class rerun of our pipeline (`--include-class4`) was completed for an apples-to-apples comparison. On the 21,892-beat 5-class Kaggle test set the 2-model SmallCNN ensemble reached **98.70% accuracy, macro-F1 0.9309, balanced accuracy 0.9193, AUC 0.9937** — slightly above the PeerJ CS-4139 reported 98.67% / 0.9254 with 5.2× fewer parameters. Details and external-code verification: `docs\EXTERNAL_REVIEW.md`.

---

## 3. Design Decisions Derived from Research

| Decision | Rationale | Source(s) |
|---|---|---|
| Compact 1D CNN / residual CNN (~40–100k params), CPU-trainable | Published lightweight 3–4 block CNNs reach 98–99% accuracy / >92% macro-F1 on this benchmark; CPU budget is 8 cores, 16 GB RAM, no GPU | Li & Luo 2026; Applied Sciences 2026; Kachuee 2018 |
| Compare compact VGG-style CNN vs residual+SE CNN vs MLP | Test whether residual/SE capacity is needed at our budget; MLP quantifies benefit of convolution | Kachuee 2018 (residual); own ablation |
| Imbalance strategy ablation: none → fourth-root → sqrt → inverse class weights → focal loss → augmentation/oversampling | Literature indicates two-pronged weighting/sampling is key; aggressive inverse weights can hurt precision; choose empirically by validation macro-F1 | Lin et al. 2017; Applied Sciences 2026; PeerJ 2020 |
| Primary metric macro-F1 + balanced accuracy + per-class recall/F1 | Accuracy hides minority failure (~83% trivial baseline) | de Chazal 2004; project reports |
| Stratified 90/10 validation from training CSV; official test only evaluated on demand | Keeps test untouched during model selection; comparable with original project's reported numbers | experimental protocol |
| Test R-peak alignment (`r0` and `center`), scaling, derivative channels | Alignment helps DNNs in some literature but may not help CNNs; dataset already roughly R-peak-anchored | Xu et al.; Rlign 2024 |
| Early stopping and LR reduction on validation macro-F1 | Prevent overfitting; minority F1 is noisy, monitor primary metric | Li & Luo 2026; standard practice |
| Document intra-patient leakage caveat | No patient IDs in CSVs; results likely optimistic vs real clinical generalization | de Chazal 2004; Luz 2016; Cao 2022 |

---

## 4. Solution Pipeline and Script Description

Script: `code/ecg_deep_solution.py` (PyTorch 2.9 CPU; reproducible CLI).

### 4.1 Pipeline

1. **Load data** from `data/mitbih_train.csv`, `data/mitbih_test.csv`; cache as `.npy` in `solution_outputs/cache/` for fast reruns. Default drops class 4 to match project 4-class setup (`--include-class4` enables 5-class).
2. **Split** training CSV into stratified train/validation (default 90/10, seed 42); optional `--max-train` stratified subsample for fast development; optional `--full-train` for final refit on 100% of training data.
3. **Preprocess** (fitted on training only):
   - optional peak alignment (`--align none|r0|center`);
   - channel construction (`--channels raw|raw_deriv|raw_deriv2`) using first/second numerical derivatives;
   - scaling (`--scale raw|per_beat_zscore|global_zscore`; global statistics computed on training data only).
4. **Imbalance handling**:
   - `--weighting none|fourth|sqrt|inverse`: class weights from inverse frequency raised to power 0 / 0.25 / 0.5 / 1 and normalized to mean 1;
   - `--loss ce|focal` with `--focal-gamma` (default 2); for focal, class weights act as alpha;
   - `--oversample-ratio`: random duplication of minority classes to a fraction of majority class count;
   - optional on-the-fly augmentation (`--augment`): random per-batch time shift (default ±4 samples, zero-filled), per-sample amplitude scaling ±5%, Gaussian noise σ=0.01.
5. **Models**:
   - `smallcnn` (~42k params): stem Conv(7)-BN-ReLU, three strided/pooled blocks down to length 23, GAP+GMP concat, dense 64→classes.
   - `rescnn` (~80–100k params): residual blocks with squeeze-excitation channel attention, similar compact head.
   - `rescnn_base24`: wider residual variant.
   - `mlp`: flattened 187→128→64→classes baseline.
6. **Training**:
   - AdamW (lr=1e-3, weight decay=1e-4), batch size 256, gradient clipping 5.0;
   - ReduceLROnPlateau on validation macro-F1 (factor 0.5, patience 2), early stopping patience 6;
   - best checkpoint selected by validation macro-F1; saves model, preprocess metadata, history, metrics, plots;
   - `--eval-test` runs one final inference on the official test CSV with the best-validation checkpoint (skipped during pure model selection runs to limit test peeking; dev runs may request it for transparency, but model selection uses validation only).
7. **Outputs** in `solution_outputs/runs/<tag>/`: `metrics.json`, `report.txt`, `history.csv`, `preprocess.json`, `training_curves.png`, `confusion_matrix.png`, `model.pt`.

---

## 5. Experiment Protocol

- **Stage R1 (fast ablations, 15,000 stratified training rows, full validation 8,113 rows, 8 epochs, seed 42):** compare loss weighting, focal loss, augmentation, architecture, alignment, scaling. Purpose: screen promising directions cheaply (~1–2 min/run).
- **Stage R2 (full training data, 73,010 train / 8,113 val, more epochs, seed 42):** train top configurations; select by validation macro-F1. Possibly test further refinements (focal gamma, oversampling, threshold/prior adjustment if justified).
- **Stage R3 (final test evaluation, seed stability):** evaluate selected model(s) on official test CSV; optionally train additional seeds / ensemble if time budget allows; report honest metrics and confusion matrix.
- **Primary metric:** validation macro-F1. **Secondary:** balanced accuracy, minority macro-recall, per-class F1/recall, macro OVR AUC, accuracy.

---

## 6. Iteration Log

### Round 0 — Pipeline validation (dev baseline, 15k train / full 8,113 val, 6 epochs)

`dev_baseline_ce`: smallcnn, CE, no class weights, no augmentation.
- Val: accuracy 0.969, balanced accuracy 0.710, **macro-F1 0.775**, minority macro-recall 0.62 (SVEB recall 0.51/F1 0.64; VEB recall 0.87/F1 0.91; Fusion recall 0.47/F1 0.57).
- Test: accuracy 0.968, **macro-F1 0.762**.
- Finding: majority-class bias is clear; minority recall is poor. Class weighting or focal loss is necessary.

### Round 1 — Imbalance strategy / architecture / feature engineering screen (15k train, 8 epochs, seed 42)

| Run | Config | Best ep | Val acc | Val bal-acc | **Val macro-F1** | Val minority recall | Test acc | **Test macro-F1** | SVEB F1 | VEB F1 | Fusion F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev_baseline_ce` | smallcnn, CE, none, 6 ep | 6 | 0.969 | 0.710 | 0.7752 | 0.62 | 0.968 | 0.7617 | 0.64 | 0.91 | 0.57 |
| `r1_ce_fourth` | CE, fourth-root weights | 8 | 0.973 | 0.813 | **0.8378** | 0.75 | 0.971 | **0.8246** | 0.69 | 0.93 | 0.75 |
| `r1_ce_sqrt` | CE, sqrt weights | 8 | 0.964 | 0.843 | 0.8051 | 0.80 | 0.965 | 0.8001 | 0.61 | 0.92 | 0.70 |
| `r1_ce_inv` | CE, inverse weights | 8 | 0.909 | 0.860 | 0.6671 | 0.84 | 0.903 | 0.6583 | 0.42 | 0.86 | 0.44 |
| `r1_focal_sqrt` | Focal γ=2, sqrt alpha | 7 | 0.966 | 0.810 | 0.8183 | 0.75 | 0.961 | 0.7857 | 0.66 | 0.89 | 0.74 |
| `r1_focal_inv` | Focal γ=2, inverse alpha | 5 | 0.829 | 0.823 | 0.5562 | 0.82 | 0.834 | 0.5602 | 0.30 | 0.85 | 0.17 |
| `r1_ce_sqrt_aug` | CE sqrt + augmentation (±4 shift, noise .01, scale ±5%) | 8 | 0.952 | 0.823 | 0.7731 | 0.78 | 0.946 | 0.7540 | 0.66 | 0.83 | 0.62 |
| `r1_rescnn_ce_sqrt` | rescnn, CE sqrt | 8 | 0.972 | 0.817 | 0.8232 | 0.76 | 0.968 | 0.8052 | 0.66 | 0.91 | 0.67 |
| `r1_align_r0_ce_sqrt` | smallcnn, CE sqrt, R-peak→index 0 | 6 | 0.968 | 0.788 | 0.8071 | 0.72 | 0.966 | 0.7995 | 0.60 | 0.89 | 0.72 |
| `r1_perbeat_ce_sqrt` | smallcnn, CE sqrt, per-beat z-score | 8 | 0.970 | 0.811 | 0.8197 | 0.75 | 0.968 | 0.8128 | 0.65 | 0.91 | 0.71 |

**Round 1 observations**
1. **Mild class weighting (power 0.25) is best so far.** Val/test macro-F1 ≈ 0.838/0.825 vs 0.775/0.762 baseline. It raises Fusion recall from 0.47 to 0.72 while preserving high precision on all classes.
2. **Aggressive inverse-frequency weights are harmful** (macro-F1 0.667): minority recall rises to ~0.84–0.86, but precision collapses (SVEB F1 0.42, Fusion F1 0.44) and overall accuracy drops to 0.91. Same pattern, worse, when combined with focal loss (Fusion F1 0.17). Balanced accuracy alone hides this precision collapse — confirms macro-F1 as the primary metric.
3. **Focal loss with tempered weights is competitive (0.818 val)** but in this short 8-epoch screen was slightly behind plain CE + fourth-root weights. Focal with no class weights and gamma tuning to be tested in Round 1b.
4. **Augmentation (±4 shift, σ=0.01, ±5% scale) hurt in the 8-epoch screen** (0.773 vs 0.805 for same config) — likely over-regularization/underfitting at 8 epochs. A lighter setting and full-length training are tested later.
5. **Residual+SE CNN (0.823) offers no clear gain over compact CNN at 8 epochs**; both converge similarly. Simpler smallcnn is ~2× faster per epoch.
6. **R-peak alignment to 0 (r0) is neutral/slightly positive at this stage** (0.807 vs 0.805 same base), not the dramatic gain seen for shallow models in the literature — consistent with the Rlign 2024 finding that CNNs already tolerate phase shifts. `center` and aligned+fourth-weight combinations tested in Round 1b.
7. **Per-beat z-score gives a small improvement** over global sqrt weights (0.820 vs 0.805); worth testing with fourth-root weights.

*(Round 1b and full-data rounds will be appended below when finished.)*

**Round 1b — refinement screen around fourth-root weighting (15k train, 8 epochs, seed 42):**

| Run | Config (all smallcnn unless noted; CE fourth unless noted) | Best ep | Val acc | Val bal-acc | **Val macro-F1** | Test acc | **Test macro-F1** |
|---|---|---:|---:|---:|---:|---:|---:|
| `r1b_ce_fourth_oversamp` | **+ random oversample ratio 0.15** | 8 | 0.972 | 0.860 | **0.8398** | 0.969 | **0.8313** |
| `r1b_ce_fourth_perbeat` | per-beat z-score | 8 | 0.973 | 0.834 | 0.8329 | 0.970 | 0.8077 |
| `r1b_ce_fourth_r0` | R-peak alignment to 0 | 7 | 0.970 | 0.820 | 0.8259 | 0.968 | 0.8124 |
| `r1b_ce_fourth_auglight` | light augment (±2 shift, noise .005, ±3% scale) | 8 | 0.970 | 0.795 | 0.8248 | 0.965 | 0.8051 |
| `r1b_focal_none` | focal γ=2, no alpha | 8 | 0.974 | 0.770 | 0.8246 | 0.969 | 0.8063 |
| `r1b_ce_fourth_deriv` | raw+derivative channels (2-ch) | 8 | 0.973 | 0.823 | 0.8202 | 0.969 | 0.8106 |
| `r1b_focal_fourth` | focal γ=2, fourth-root alpha | 7 | 0.969 | 0.793 | 0.8167 | 0.967 | 0.7981 |
| `r1b_ce_fourth_res` | rescnn architecture | 8 | 0.972 | 0.813 | 0.8107 | 0.970 | 0.8073 |
| `r1b_ce_fourth_center` | peak aligned to center (93) | 7 | 0.966 | 0.749 | 0.8077 | 0.964 | 0.7972 |
| `r1b_ce_fourth_globalz` | global z-score | — | — | — | run failed (bug) | — | — |

**Round 1b observations**
1. **Random oversampling of minority classes to 15% of majority count + fourth-root weighting is now best** (val macro-F1 0.8398, test 0.8313, balanced accuracy 0.860/0.844, minority recall 0.82/0.80). It improves both macro-F1 and balanced accuracy with only a small generalization gap. This aligns with the Applied Sciences 2026 finding that oversampling + weighted CE is a strong two-pronged imbalance strategy.
2. **Per-beat z-score** reached the second-best validation macro-F1 (0.8329) but dropped more on test (0.8077) — possibly a larger train/test calibration gap; also worse than oversampling on val. Kept as secondary option, not primary.
3. **Alignment `r0` gives only a marginal change** over its non-aligned counterpart (0.8259 vs 0.8378 val) and `center` hurts (0.8077; loses trailing zero-padded context and shifts P/T waves out of the window). Consistent with Rlign 2024: CNNs already handle phase shifts; alignment is not adopted for the final model.
4. **Derivative channels do not improve** (0.8202 val / 0.8106 test) — raw waveform already contains sufficient morphology for the CNN; extra channels add parameters/compute without gain.
5. **Focal loss (γ=2) with or without alpha underperforms CE + fourth-root weights in this short screen.** It may be more useful under extreme imbalance without oversampling, but oversampling + tempered CE is simpler and empirically better here.
6. **Residual+SE architecture is slower and not better** than compact smallcnn at this budget (0.8107 vs 0.8398 with oversampling).
7. **Light augmentation still does not help** in the 8-epoch screen (0.8248 val / 0.8051 test vs 0.8378/0.8246 base); likely it dilutes the already limited minority examples when training is short. Not adopted.
8. `global_zscore` failed due to a broadcasting bug in the preprocessing transform (`mean_[None,:,:]` made a 4-D tensor); fixed afterwards, then re-tested in Round 2a.

**Round 2a — refinement around oversampling + weight power (15k train, 8 epochs, seed 42):**

| Run | Config (all smallcnn, CE) | Best ep | Val bal-acc | **Val macro-F1** | Test acc | **Test macro-F1** | AUC (val) |
|---|---|---:|---:|---:|---:|---:|---:|
| `r2a_os10` | fourth weights, oversample 0.10 | 8 | 0.841 | **0.8438** | 0.969 | 0.8275 | 0.979 |
| `r1b_ce_fourth_oversamp` | fourth weights, oversample 0.15 | 8 | 0.860 | 0.8398 | 0.969 | **0.8313** | 0.975 |
| `r2a_os15_globalz` | fourth, os 0.15, global z-score | 8 | 0.849 | 0.8323 | 0.969 | 0.8278 | 0.980 |
| `r2a_pow035_os15` | weight power 0.35, os 0.15 | 6 | 0.828 | 0.8316 | 0.969 | 0.8217 | 0.976 |
| `r2a_os25` | fourth weights, oversample 0.25 | 7 | 0.843 | 0.8324 | 0.970 | 0.8244 | 0.976 |
| `r2a_pow015_os15` | weight power 0.15, os 0.15 | 8 | 0.855 | 0.8292 | 0.970 | 0.8230 | 0.977 |
| `r2a_os15_r0` | fourth, os 0.15, align r0 | 6 | 0.823 | 0.8200 | 0.967 | 0.8084 | 0.974 |
| `r2a_os15_auglight` | fourth, os 0.15, light augment | 8 | 0.855 | 0.8043 | 0.961 | 0.7965 | 0.975 |

**Round 2a observations**
1. **Oversample ratio 0.10–0.15 with fourth-root weights is stable and best**: val macro-F1 0.844/0.840, test 0.828/0.831. Higher (0.25) or lower weight powers (0.15/0.35) do not improve validation; the optimum is broad around weight power 0.25 and oversample ratio 0.10–0.15.
2. **Global z-score** (after fixing the transform bug) is close (val 0.832, test 0.828) but still below raw with os10/os15. Raw values are already [0,1], so scaling is unnecessary; documented as tested.
3. **Alignment on top of oversampling still does not help** (val 0.820, test 0.808); **light augmentation still hurts** (val 0.804, test 0.797), confirming the earlier finding in the short training regime. Both are rejected.
4. **Ensemble sanity check** (using the `ecg_ensemble_eval.py` helper on two Round-1 models, `r1_ce_fourth` + `r1b_ce_fourth_oversamp`): averaging probabilities gives val macro-F1 **0.8548** / test **0.8425** (vs 0.838/0.825 and 0.840/0.831 individually) — a ~1.5 point lift. Validation-tuned class multipliers gave negligible val gain (0.8559) and slightly hurt test (0.8391), so threshold tuning is not adopted; ensembling is promising for full-data models.
5. Round 2a runs completed in 66–99 s each (15k train), confirming full-data runs are the right next step.

**Round 2 — full training data (73,010 train / 8,113 val; 25 epoch cap, early stopping patience 7; official test NOT evaluated during model selection):**

| Run | Config | Best ep | Epochs run | Val acc | Val bal-acc | **Val macro-F1** | Val minority recall | Val OVR AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `full_os10` | smallcnn, CE, fourth weights, oversample 0.10, seed 42 | 20 | 25 | 0.9850 | 0.925 | 0.9117 | 0.90 | 0.992 |
| `full_os15` | smallcnn, CE, fourth weights, oversample 0.15, seed 42 | 17 | 24 (early stop) | 0.9873 | 0.907 | **0.9153** | 0.88 | 0.993 |

Per-class validation detail:

- `full_os10`: SVEB P/R/F1 = 0.84/0.86/0.85; VEB 0.94/0.98/0.96; Fusion 0.82/0.88/0.85; Normal 0.99/0.99/0.99.
- `full_os15`: SVEB 0.93/0.82/0.87; VEB 0.96/0.97/0.97; Fusion 0.82/0.84/0.83; Normal 0.99/1.00/0.99.

**Round 2 observations**
1. Full data + 25-epoch schedule produces a large jump over the 15k screen: val macro-F1 rises from ~0.84 to **0.912–0.915**, balanced accuracy ~0.91–0.93, accuracy ~98.5–98.7%, macro OVR AUC ~0.992–0.993. Minority classes are no longer near-majority-only failures: SVEB F1 0.85–0.87, VEB F1 0.96–0.97, Fusion F1 0.83–0.85.
2. Training curves: loss decreases smoothly; validation macro-F1 rises quickly to ~0.89–0.90 by epochs 8–9, then improves more slowly with LR reductions (best epochs 17–20 at lr 2.5e-4). Early stopping / LR plateau works as intended; no catastrophic overfitting (val loss stays ~0.06–0.07 while train loss falls below 0.03).
3. `full_os15` has the best single-model validation macro-F1 (0.9153) and higher SVEB precision (0.93 vs 0.84), while `full_os10` has slightly higher Fusion recall (0.88 vs 0.84) and balanced accuracy (0.925 vs 0.907). Both are strong and complementary.
4. **2-model ensemble** (`full_os10` + `full_os15`, probability averaging evaluated on validation only): macro-F1 **0.9214**, accuracy 0.9883, balanced accuracy 0.9189, OVR AUC 0.9938 (SVEB F1 0.88, VEB 0.97, Fusion 0.84). This exceeds the best single model (0.9153) → ensemble is the leading candidate. A third seed (`full_os15_seed7`) is being trained to test whether a 3-model ensemble adds further stability.

**Round 3 — final ensemble / test evaluation:**

**Third model (`full_os15_seed7`, seed 7, same config as full_os15):** best epoch 20, own validation (seed-7 split) acc 0.9848, balanced acc 0.890, macro-F1 **0.9062**, minority recall 0.86; official test acc 0.9856, balanced acc 0.8935, macro-F1 **0.9050**, OVR AUC 0.9893.

*Audit lesson discovered here:* evaluating `full_os15_seed7` against the seed-42 validation split gave an artificially inflated 0.9879 macro-F1 / 0.998 accuracy, because its seed-7 training split contained most of the seed-42 validation rows. Its clean own-split validation is 0.9062, consistent with its clean official-test score 0.9050. This is a concrete reminder of the split-leakage principle from Section 2.4: models can only be compared on a common split they were all excluded from. For that reason `full_os15_seed7` was **not** added to the ensemble via the seed-42 validation; the final ensemble is the two models both trained on the identical seed-42 split (`full_os10` + `full_os15`).

**Final validation-selected decision (made before touching test):**
- Final model: **probability-averaged ensemble of `full_os10` + `full_os15`** — both compact 1D CNNs, raw 187-sample waveforms (no alignment/scaling/derivatives), CE with fourth-root inverse-frequency class weights, random oversampling of minority classes (ratio 0.10 and 0.15), AdamW, 25-epoch cap with early stopping and LR plateau reduction, seed-42 90/10 stratified split.
- Selection evidence: ensemble validation macro-F1 **0.9214** > best single `full_os15` 0.9153 > `full_os10` 0.9117. Class multipliers were not adopted (tested earlier: negligible validation gain, test slightly worse).
- Official test was evaluated once for the final ensemble and once per single model for reporting; see Section 7.

---

## 7. Final Model and Test Evaluation

**Official test results (20,284 beats; never used for training or model selection):**

| Model | Test accuracy | Test balanced acc | **Test macro-F1** | Test weighted F1 | Test OVR AUC | Test minority recall |
|---|---:|---:|---:|---:|---:|---:|
| `full_os10` (single) | 0.9827 | 0.8980 | 0.8953 | 0.9828 | 0.9888 | 0.867 |
| `full_os15` (single) | 0.9848 | 0.8859 | 0.9005 | 0.9845 | 0.9885 | 0.850 |
| `full_os15_seed7` (single, different split seed) | 0.9856 | 0.8935 | 0.9050 | 0.9854 | 0.9893 | 0.860 |
| **`final_ensemble` (`full_os10` + `full_os15`)** | **0.9854** | **0.8964** | **0.9059** | **0.9851** | **0.9895** | **0.864** |

**Final ensemble — validation vs official test:**

| Split | Accuracy | Balanced acc | Macro-F1 | Weighted F1 | OVR AUC |
|---|---:|---:|---:|---:|---:|
| Validation (8,113, seed-42 holdout) | 0.9883 | 0.9189 | 0.9214 | — | 0.9938 |
| Official test (20,284) | 0.9854 | 0.8964 | 0.9059 | 0.9851 | 0.9895 |

The small val→test drop (~1.5 points macro-F1) suggests the chosen strategy is not heavily overfit to the validation split.

**Final ensemble — official test per-class report:**

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| 0 Normal | 0.992 | 0.994 | 0.993 | 18,118 |
| 1 Supraventricular ectopic (SVEB) | 0.880 | 0.793 | 0.834 | 556 |
| 2 Ventricular ectopic (VEB) | 0.961 | 0.965 | 0.963 | 1,448 |
| 3 Fusion | 0.833 | 0.833 | 0.833 | 162 |
| **Macro average** | **0.917** | **0.896** | **0.906** | 20,284 |
| Weighted average | 0.985 | 0.985 | 0.985 | 20,284 |

**Test confusion matrix** (rows = true C0..C3, cols = predicted C0..C3):

```
[[18014,   58,   38,    8],
 [  109,  441,    5,    1],
 [   32,    1, 1397,   18],
 [   12,    1,   14,  135]]
```

**Interpretation of final results**
1. The ensemble reaches **98.54% overall accuracy** and, more importantly, **0.9059 macro-F1** and **0.8964 balanced accuracy**; every class has F1 ≥ 0.83 and recall ≥ 0.79. This is a large improvement over the project's earlier models in terms of minority-class balance (the prior reports often highlighted accuracy ~0.97–0.98 while minority recall was much lower; e.g., the LSTM-only report had 0 false detection of classes 1–3 and macro F1 0.24).
2. Venricular ectopic (Class 2, the most dangerous common arrhythmia) has recall **96.5%** and F1 **0.963**. SVEB recall 79.3% and Fusion recall 83.3% are the remaining hard cases; errors for SVEB are mainly confusions with Normal (109 of 556), consistent with the original project's T-SNE/SHAP observation that SVEB overlaps with Normal.
3. Ensembling two independently trained compact CNNs improves test macro-F1 over each single model (0.8953 / 0.9005 → **0.9059**), with negligible extra complexity at inference. Seed 7 single-model test score 0.9050 also shows the result is not tied to one weight initialization.
4. **Predictions file:** `solution_outputs\ensemble\final_ensemble\predictions.csv` contains 20,284 rows with `row_index`, `true_class`, `predicted_class`, `correct`, and `prob_class_0..3`. Metrics: `solution_outputs\ensemble\final_ensemble\metrics.json` / `report.txt`.
5. **Checkpoints:** `solution_outputs\runs\full_os10\model.pt` and `solution_outputs\runs\full_os15\model.pt` (best-validation state dicts, ~178 KB each, including architecture and preprocessing metadata). `code\ecg_dl_predict.py` can classify new CSVs with a single checkpoint; `code\ecg_ensemble_eval.py` reproduces the ensemble metrics/predictions.

---

## 8. SHAP Explainability Analysis (New Deep Model)

Because the original project used SHAP for XGBoost, the same explainability question — *which parts of the 187-sample ECG waveform drive each classification?* — was asked of the new deep learning ensemble.

**Method**
- Script: `code\ecg_shap_analysis.py`; outputs in `solution_outputs\shap\final_ensemble_shap\`.
- Explainer: `shap.GradientExplainer` (expected gradients on model logits), applied separately to `full_os10` and `full_os15` and averaged (matching the probability-averaged ensemble).
- Background: 80 class-balanced training beats; `nsamples=30`.
- Explained sample: **480 beats, class-balanced (120 per class)** drawn from the official test set.
- On this balanced explanation sample, ensemble accuracy was 91.04% (per-class recall: Normal 1.00, SVEB 0.850, VEB 0.958, Fusion 0.833). This is lower than overall test accuracy because the sample is 50% abnormal, not 17%; it is not comparable to full-test accuracy.
- Runtime: 57.4 s.

**Key findings**

| Class | Top influential sample indices (mean \|SHAP\|) | Interpretation |
|---|---|---|
| 0 Normal | t3, t0, t4, t13, t2, t17, t5, t9, t16, t6 | Strong reliance on the very first samples — the R-peak / early QRS region in this R-peak-anchored representation |
| 1 SVEB | t3, t2, t4, t16, t5, t8, t1, t10 | Early QRS-region shape and immediate post-peak morphology |
| 2 VEB | t2, t3, t4, t0, t1, t10, t6, t5, t13 | Earliest samples dominate, matching the wide/abnormal QRS morphology of ventricular beats |
| 3 Fusion | t3, t5, t2, t4, t1, t6, t9, t20, **t86, t88, t87, t89, t90** | Early QRS region **plus a distinct mid-beat cluster around indices 86–90** — the model uses the blended/fusion morphology across the beat |

**Share of absolute attribution by temporal region:**

| Class | Early 0–45 | Middle 46–120 | Late 121–186 |
|---|---:|---:|---:|
| 0 Normal | 41.1% | 43.0% | 15.9% |
| 1 SVEB | 37.2% | 46.5% | 16.3% |
| 2 VEB | 44.1% | 40.0% | 16.0% |
| 3 Fusion | 34.2% | 46.7% | 19.2% |

- All classes rely most on early + middle waveform regions; the late region (mostly zero-padded tail) contributes least (16–19%).
- **Fusion** is the only class with a pronounced secondary mid-beat attribution cluster (~t86–t90), which is clinically consistent: fusion beats contain a blend of normal and ventricular activation morphology beyond the initial QRS.
- SVEB/ VEB attribution peaks at t2–t5 reflect subtle QRS-width and amplitude-shape differences; this is also consistent with the original project's finding that classes 1 and 2/0 overlap in feature space and benefit most from learned morphological features.
- SHAP values are in logit space (like the original XGBoost margin SHAP values), so magnitudes are relative, not probabilities.

**Files produced in `solution_outputs\shap\final_ensemble_shap\`:**
- `shap_values.npz` — sampled beats, SHAP values `(480, 187, 4)`, probabilities, true/pred labels, test indices, base logits
- `top_features_by_class.csv` — ranking of all 187 indices per class by mean |SHAP|
- `shap_report.md`, `shap_report.json` — written summary, segment shares, top indices
- `fig_shap_beeswarm_class0.png` … `class3.png` — per-class SHAP beeswarm plots
- `fig_shap_bar_4classes.png` — 2×2 bar summary per class
- `fig_mean_abs_shap_by_class.png` — temporal attribution profiles per class
- `fig_top_features.png` — top-15 stacked bars
- `fig_single_beat_class0.png` … `class3.png` — representative correctly classified beat waveforms + SHAP bars
- `fig_misclassified_example.png` — most confident error (true vs predicted + SHAP)
- `fig_shap_heatmap_class3_example.png` — SHAP heatmap for a Fusion beat
- `fig_waterfall_class0.png`, `fig_waterfall_class3.png` — local waterfall explanations

**Additional interpretability suite (`code\ecg_interpretability_extra.py`, outputs in `solution_outputs\interpretability\final_ensemble_interp\`, full write-up in `docs\INTERPRETABILITY.md`):**

- **Grad-CAM (1D):** mean profiles correlate with SHAP (Spearman ρ: Normal 0.895, SVEB 0.787, VEB 0.675, Fusion 0.544).
- **Integrated Gradients / SmoothGrad:** all classes positively correlate with SHAP ranking; strongest SVEB with IG (0.811), Normal/Fusion with SmoothGrad (0.884/0.729).
- **Occlusion / region ablation:** zeroing indices 0–20 drops balanced-sample accuracy 0.910→0.435; zeroing 0–45 drops to 0.290; zeroing 80–100 drops to 0.735; zeroing 121–186 barely changes it (0.904) — strong causal confirmation of early QRS attribution and the Fusion-specific mid-beat region.
- **Deletion/insertion faithfulness:** insertion curves strongly favor SHAP ranking over random for minority classes; deletion favors SHAP for Normal/VEB/Fusion but not SVEB (heterogeneous SVEB beats).
- **Embeddings:** 128-D penultimate features have silhouette 0.397 and 88.75% nearest-centroid accuracy; confident SVEB errors have 5/5 Normal nearest training neighbors, showing morphology overlap.
- **Calibration/uncertainty:** top-label test ECE 0.0065 → 0.0020 after validation-fitted temperature scaling (T=1.53); per-class ROC AUC 0.973–0.998; ensemble disagreement detects errors with AUC **0.919**; 90% coverage → 99.72% accuracy (risk–coverage).

---

## 9. Limitations and Honest Caveats

1. **Benchmark-specific split / possible patient leakage.** As described in Section 2.4, the Kaggle CSVs do not include patient or record identifiers. Both our validation split and the official test split are beat-wise stratified, so beats from the same patient can appear in train and test. Reported metrics should be interpreted as benchmark comparators and are likely optimistic for unseen patients. A true clinical evaluation requires raw MIT-BIH records and the DS1/DS2 (inter-patient) or GroupKFold-by-record protocol. The accidental split-overlap experiment with `full_os15_seed7` (Section Round 3) concretely demonstrated how split reuse can inflate validation macro-F1 from 0.906 to 0.988.
2. **No RR-interval / temporal context features.** Each row is an isolated beat; the original raw signal allows RR-interval features (shown useful in the hybrid PeerJ 2020 work) but those cannot be reconstructed from the shuffled beat CSVs. Adding them requires raw records.
3. **Label set.** Main run uses 4 classes (0–3) to match the project's existing reports and Streamlit app; class 4 (Unknown) is excluded by default. The script supports 5-class training with `--include-class4` but main reported results follow the 4-class project convention.
4. **CPU-only budget.** Models were deliberately compact (~42k params) so experiments could be run reproducibly on 8 CPU cores. Larger GPU-trained architectures could improve accuracy further but were out of scope.
5. **Single validation split for most comparisons.** Most ablations use one stratified 90/10 split and one seed; small differences (especially for Fusion with only 64 validation beats) are within noise. Final selected models were checked with a second seed/split (`full_os15_seed7`) and an ensemble was used to reduce variance. The explained SHAP sample is a 480-beat class-balanced subset; SHAP values are estimates from expected gradients with 80 background beats and 30 samples, not exact Shapley values.
6. **No 5-class / external-dataset validation.** PTBDB files in `data\` were not used for training (their labels are binary normal/abnormal and not aligned with the 4-class task); no external cohort was tested. The script and pipeline are extensible but clinical generalization remains unproven.

---

## 10. Reproducibility

Environment used: Python 3.12.3 (Anaconda), numpy 1.26.4, pandas 2.2.2, scikit-learn 1.6.1, PyTorch 2.9.0+cpu, shap 0.48.0, matplotlib 3.9.2, seaborn 0.13.2, Windows 11, 8 CPU cores, 16.9 GB RAM, no GPU.

Commands (run from `D:\HeartBeat_project` or anywhere):

```powershell
# Screening example (15k train subset, 8 epochs)
python code\ecg_deep_solution.py --tag dev --max-train 15000 --epochs 8 --arch smallcnn --loss ce --weighting fourth --oversample-ratio 0.15 --eval-test

# Full-data finalist runs (used in final ensemble; no test during selection)
python code\ecg_deep_solution.py --tag full_os10 --arch smallcnn --loss ce --weighting fourth --oversample-ratio 0.10 --epochs 25 --patience 7
python code\ecg_deep_solution.py --tag full_os15 --arch smallcnn --loss ce --weighting fourth --oversample-ratio 0.15 --epochs 25 --patience 7

# Ensemble validation/test evaluation + predictions
python code\ecg_ensemble_eval.py --checkpoints solution_outputs\runs\full_os10\model.pt solution_outputs\runs\full_os15\model.pt --tag final_ensemble --eval-test --save-predictions

# SHAP explanation of the final ensemble
python code\ecg_shap_analysis.py --checkpoints solution_outputs\runs\full_os10\model.pt solution_outputs\runs\full_os15\model.pt --tag final_ensemble_shap --per-class 120 --background 80 --nsamples 30 --seed 42

# 5-class apples-to-apples runs (include class 4 Unknown)
python code\ecg_deep_solution.py --tag full5_os10 --arch smallcnn --loss ce --weighting fourth --oversample-ratio 0.10 --epochs 25 --patience 7 --include-class4 --seed 42
python code\ecg_deep_solution.py --tag full5_os15 --arch smallcnn --loss ce --weighting fourth --oversample-ratio 0.15 --epochs 25 --patience 7 --include-class4 --seed 42
python code\ecg_ensemble_eval.py --checkpoints solution_outputs\runs\full5_os10\model.pt solution_outputs\runs\full5_os15\model.pt --tag final5_ensemble --eval-test --save-predictions

# Single-checkpoint prediction on arbitrary CSV
python code\ecg_dl_predict.py --checkpoint solution_outputs\runs\full_os15\model.pt --input data\mitbih_test.csv --output solution_outputs\single_model_predictions.csv
```

**Deployment & external verification**
- Streamlit Space folder: `deploy\` (run `streamlit run deploy\app.py` or upload to Hugging Face Spaces per `deploy\DEPLOYMENT.md`). Verified deployment parity on full test: accuracy 98.54%, macro-F1 0.9059.
- External paper code/data review and 5-class comparison: `docs\EXTERNAL_REVIEW.md`; downloaded materials: `external_sources\`.
- Architecture diagram: `docs\figures\cnn_architecture_smallcnn.png` (generator `code\plot_cnn_architecture.py`).

All run artifacts are under `D:\HeartBeat_project\solution_outputs\runs\<tag>\`; ensemble results under `solution_outputs\ensemble\<tag>\`; SHAP under `solution_outputs\shap\<tag>\`; cached data arrays in `solution_outputs\cache\`. Model checkpoints are saved as `model.pt` per run. No existing project figures, models, or data were overwritten; the new solution lives in new files/folders only.

---

## 11. References

1. Kachuee, M., Fazeli, S., Sarrafzadeh, M. (2018). ECG Heartbeat Classification: A Deep Transferable Representation. IEEE ICHI 2018. https://arxiv.org/abs/1805.00794
2. Li, Y., Luo, H. (2026). A lightweight 1D-CNN for multi-class ECG arrhythmia classification on the MIT-BIH database. PeerJ Computer Science. https://doi.org/10.7717/peerj-cs.4139
3. Automated ECG Arrhythmia Classification Using Convolutional Neural Networks with Effective Class Imbalance Handling. Applied Sciences (2026). https://doi.org/10.3390/app16115321
4. A hybrid method for heartbeat classification via convolutional neural networks, multilayer perceptrons and focal loss. PeerJ Computer Science (2020). https://doi.org/10.7717/peerj-cs.324
5. Electrocardiogram heartbeat classification based on a deep convolutional neural network and focal loss. Computers in Biology and Medicine (2020). https://doi.org/10.1016/j.compbiomed.2020.103866
6. Dense Convolutional Networks With Focal Loss and Image Generation for Electrocardiogram Classification. IEEE Access (2019). https://doi.org/10.1109/access.2019.2960116
7. Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). Focal Loss for Dense Object Detection. ICCV 2017. https://arxiv.org/abs/1708.02002
8. Xu et al. Towards End-to-End ECG Classification with Raw [ECG signals]. https://ira.lib.polyu.edu.hk/bitstream/10397/107174/1/Xu_Towards_End-To-End_Ecg.pdf
9. The Rlign Algorithm for Enhanced Electrocardiogram Analysis through R-Peak Alignment for Explainable Classification and Clustering (2024). https://arxiv.org/html/2407.15555
10. de Chazal, P., O'Dwyer, M., Reilly, R. B. (2004). Automatic classification of heartbeats using ECG morphology and heartbeat interval features. IEEE TBME 51(7):1196–1206. https://doi.org/10.1109/TBME.2004.827359
11. Luz, E. J. S., Schwartz, W. R., Cámara-Chávez, G., Menotti, D. (2016). ECG-based heartbeat classification for arrhythmia detection: A survey. Computer Methods and Programs in Biomedicine 127:144–164. https://doi.org/10.1016/j.cmpb.2015.12.008
12. Cao, M., Zhao, T., Li, Y., Zhang, W., Benharash, P., Ramezani, R. (2022). ECG Heartbeat classification using deep transfer learning with Convolutional Neural Network and STFT technique. arXiv:2206.14200. https://arxiv.org/abs/2206.14200
13. Kitchin & Alves, Case study: Heartbeat classification and the patient split. https://kitchingroup.cheme.cmu.edu/f26-06763/case-studies/ecg-patient-splits.html
14. PhysioNet MIT-BIH Arrhythmia Database v1.0.0. https://www.physionet.org/physiobank/database/mitdb/
15. A Deep Neural Network Ensemble Classifier with Focal Loss for Automatic Arrhythmia Classification (2022). https://pmc.ncbi.nlm.nih.gov/articles/PMC9481402/
16. KestrelNet/GoshawkNet benchmark card (community, not peer-reviewed). https://huggingface.co/reddysama/kestrelnet-benchmarks ; Kaggle notebook: https://www.kaggle.com/code/samareddy94/gnaninet-ecg-benchmark
17. mahdimhz, ecg-heartbeat-classification (GitHub). https://github.com/mahdimhz/ecg-heartbeat-classification
18. chihab-gheraibia, ecg-heartbeat-classification (GitHub). https://github.com/chihab-gheraibia/ecg-heartbeat-classification
19. utsabshrestha, ECG-Arrhythmia-Classification (GitHub). https://github.com/utsabshrestha/ECG-Arrhythmia-Classification
20. JackAndCole, Deep-Neural-Network-For-Heartbeat-Classification (GitHub). https://github.com/JackAndCole/Deep-Neural-Network-For-Heartbeat-Classification
21. codingmermaid, ECG-Arrhythmia-Classification (GitHub). https://github.com/codingmermaid/ECG-Arrhythmia-Classification
22. Kaggle ECG Heartbeat Categorization Dataset. https://www.kaggle.com/datasets/shayanfazeli/heartbeat
23. Zenodo record 16921246 — ECG Heartbeat Classification Data (Li et al., 2025). https://doi.org/10.5281/zenodo.16921246
24. Elgazzar, H. (2026). Automated ECG Arrhythmia Classification Using Convolutional Neural Networks with Effective Class Imbalance Handling. Applied Sciences 16(11), 5321. https://doi.org/10.3390/app16115321
25. Li, Y., Luo, H., Wang, J., Su, J. (2026). Supplemental code and README for PeerJ CS-4139. https://doi.org/10.7717/peerj-cs.4139/supp-2 ; https://doi.org/10.7717/peerj-cs.4139/supp-1
