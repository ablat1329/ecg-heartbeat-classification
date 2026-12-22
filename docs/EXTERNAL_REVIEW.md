# External Code / Data Review and 5-Class Apples-to-Apples Comparison

**Date:** 2026-12-20  
**Purpose:** audit the two closest recent published solutions on the MIT-BIH heartbeat task (Li et al., PeerJ CS 4139; Elgazzar, Applied Sciences 16(11):5321), obtain their code/data where possible, verify compliance, and run our pipeline in 5-class mode for direct comparison.

All downloaded external material lives under `D:\HeartBeat_project\external_sources\` and is separated from main project files.

---

## 1. PeerJ CS 4139 — Li, Luo, Wang & Su (2026)

**Citation:** Li Y, Luo H, Wang J, Su J. 2026. *A lightweight 1D-CNN for multi-class ECG arrhythmia classification on the MIT-BIH database.* PeerJ Computer Science 12:e4139. https://doi.org/10.7717/peerj-cs.4139  
**Reported:** 5-class accuracy **0.9867**, macro-F1 **0.9254**, AUC-ROC ~0.994; SVEB F1 0.8537, Fusion F1 0.8250; 3-layer CNN ~400k params; GPU training, 5-fold stratified CV then full retrain.

### Code obtained
- Downloaded from PeerJ Supplemental Files:
  - `external_sources\peerj_cs4139\PythonSourceCode.py` (27,729 bytes)
  - `external_sources\peerj_cs4139\Readme.md` (5,516 bytes)
- Full details in `external_sources\peerj_cs4139\SMOKE_TEST_NOTES.md`.

### Data compliance (confirmed)
- Zenodo record 16921246 (`database.zip`, 87,298,284 bytes) MD5 **`56f9d252dc40c90c12aa027bd23ab4e4`** matches the Zenodo API metadata.
- Extracted `mitbih_train.csv` MD5 `7c3ef5146d05335606917778cc899b83` and `mitbih_test.csv` MD5 `40a06a9d63289349aa2d9f8dfa41d3da` are **byte-identical to our local data files**.
- The code expects exactly these two files with 188 columns, no header — same as our benchmark.

### Architecture found in code
`CNN1D`: Conv1d(1→32,k5)+BN+ReLU+MaxPool → Conv1d(32→64,k3)+BN+ReLU+MaxPool → Conv1d(64→128,k3)+BN+ReLU+AdaptiveAvgPool1d(25) → Flatten(3200) → Linear(128)+ReLU+Dropout(0.3) → Linear(5). **441,925 parameters** (paper says ~400k).

### Code-vs-paper discrepancies
1. **Class weighting:** paper abstract/method text says "standard cross-entropy loss without class weighting"; code always uses inverse-frequency class-weighted CE (`compute_class_weight("balanced")`), and README states class-weighted CE.
2. **Early stopping / LR metric:** paper says validation loss; code uses **validation macro-F1** for ReduceLROnPlateau (patience 5) and early stopping (patience 8).
3. **Final retrain:** paper says final model uses average best epoch from CV; code passes `X` as both train and validation with `is_final_train=True`, saves last epoch, and runs the global `EPOCHS` argument (default 100).
4. **TSNE:** runs on all 21,892 test samples × 3,200 features with `n_iter=1000` (impractically slow on CPU; inside try/except).
5. Parameter count 441,925 vs "~400k".

### Smoke test executed (isolated copy; original untouched)
`external_sources\peerj_cs4139\smoke_test\peerj_smoke.py` with only CPU-test adjustments:
- `NUM_WORKERS = 0`; TSNE `n_iter=250`; reduced stratified CSVs (`smoke_run/`: 2,500 train, 600 test); `--epochs 2 --batch-size 64`.
- **Result:** all 3 stages (5-fold CV, final training, test + t-SNE + artifacts) completed with **no errors in ~56 s**. Smoke-test test accuracy 0.8167 / macro-F1 0.7819 / OVR AUC 0.9726 (reduced subset + 2 epochs; **not** comparable to paper).
- Outputs: `external_sources\peerj_cs4139\smoke_run\results\` (models, scalers, metrics, classification CSVs, t-SNE CSV, logs).

**Verdict:** code is available, self-contained, runs cleanly, and uses the exact same data; paper-text discrepancies (weighting/early-stop/final schedule) should be kept in mind when comparing to its reported numbers. Full 5-fold × up to 100 epochs × 6 runs + full t-SNE is GPU-scale and was not reproduced.

---

## 2. Applied Sciences 2026 — Elgazzar

**Citation:** Elgazzar H. 2026. *Automated ECG Arrhythmia Classification Using Convolutional Neural Networks with Effective Class Imbalance Handling.* Applied Sciences 16(11):5321. https://doi.org/10.3390/app16115321  
**Reported:** 5-class accuracy **99.18%**, macro-F1 **96.38%**, weighted F1 99.19%, ventricular recall 98.32%; 4-block CNN **398,469 parameters**; random oversampling to 35% of majority + inverse-frequency weighted CE; trained on CPU, converged epoch 59 (100 max).

### Code availability
❌ **No official code released.** Data Availability says data are from PhysioNet MIT-BIH and "original contributions are presented in the article." Web search found no GitHub/Zenodo repository for this paper. We therefore wrote an **independent reimplementation** from the paper text, Algorithm 1, and Table 3.

### Reconstruction folder
`external_sources\applsci_2026\` — `applsci_repro.py`, `README.md`, `runs\smoke\`, `mitdb_beats_180.npz`.

### Verified matches against the paper
| Item | Paper | Reconstruction |
|---|---|---|
| Total parameters | 398,469 | **398,469** exact |
| Layer shapes | (B,32,90),(B,64,45),(B,128,22),(B,256,4)→1024→256→5 | all match exact |
| Valid beats | 109,117 | **109,117** (N 90,363; S 2,781; V 7,129; F 802; Q 8,042) |
| Split | 68/12/20, test 21,824 | train 74,199 / val 13,094 / test **21,824** |
| Oversampling | 35% of majority | floor(0.35×n0), train-only |
| Class weights | ≈[0.481,1.366,1.376,1.369,1.370] | same formula; full-split values match pattern |

### Data obtained
- Official PhysioNet MIT-BIH ZIP archive downloaded to `external_sources\physionet_mitdb_1.0.0_full\mitdb.zip` (77,030,320 bytes) and extracted: 48 records with `.dat/.hea/.atr`. (An earlier direct per-file download in `physionet_mitdb_1.0.0\` was superseded by the full ZIP.)
- Preprocessing implemented: per-record z-score, MLII channel (records 102/104 have only V5/V2 → first channel fallback), 180-sample window `[R−90,R+90)`, AAMI mapping `N={N,L,R}, S={A,a,J,S}, V={V}, F={F}, Q={/,f,Q}` (excluding `e,j,E` yields the exact 109,117 count).

### Smoke test
`--arch-check` passes exactly; `--smoke --epochs 1` completed end-to-end in **13.3 s** on CPU (5,960 oversampled train rows after reduced 3,000-row subset): val acc 0.5867, test acc 0.5767/macro-F1 0.5195 — pipeline validation only. Full run projected ~5 h on 8-core CPU; not executed.

### Discrepancies/ambiguities in the paper
1. No code released.
2. Window stated as 180 samples, then "This is 181 samples, including the R-peak"; Table 3 shapes require **180**.
3. Section 4.1.1 says JSON files from Kaggle distribution; Data Availability says PhysioNet MIT-BIH. We used official PhysioNet records and reproduced the reported 109,117 count and 21,824 test size.
4. Random seed and exact channel handling for records 102/104 are not specified; we assumed seed 42 and first-channel fallback.
5. **Different protocol from Kaggle-CSV benchmark:** raw PhysioNet records, 180-sample windows, own split/test (21,824) vs Kaggle 187-sample windows/test (21,892 total; 20,284 for 4-class). Its numbers cannot be directly compared with Kaggle-CSV results without re-running on the same data.

---

## 3. Our 5-Class Apples-to-Apples Run (same Kaggle data as PeerJ / published 5-class work)

To compare fairly with the 5-class literature, our pipeline was run with `--include-class4` (classes 0–4) using the identical training recipe as the final 4-class model:
- SmallCNN (~42k params per model), raw 187 samples, CE with fourth-root class weights, random oversampling 0.10 / 0.15, seed-42 stratified 90/10 split of the official 87,554-row training CSV, 25-epoch cap, early stopping patience 7.
- Validation-selected; official test (21,892 beats including class 4) evaluated after selection.

**Validation results (8,756 rows, stratified 10% of training):**

| Run | Best epoch | Val accuracy | Val balanced acc | Val macro-F1 | Val OVR AUC |
|---|---:|---:|---:|---:|---:|
| `full5_os10` | 24 | 0.9870 | 0.9310 | 0.9313 | 0.9964 |
| `full5_os15` | 22 | 0.9864 | 0.9216 | 0.9250 | 0.9952 |
| `final5_ensemble` (prob. average) | — | 0.9872 | 0.9288 | **0.9318** | — |

**Official test results (21,892 beats including class 4; never used for training or selection):**

| Model | Test accuracy | Test balanced acc | Test macro-F1 | Test weighted F1 | Test OVR AUC | Minority macro-recall |
|---|---:|---:|---:|---:|---:|---:|
| `full5_os10` | 0.9853 | 0.9220 | 0.9229 | 0.9852 | 0.9923 | 0.9041 |
| `full5_os15` | 0.9857 | 0.9156 | 0.9252 | 0.9855 | 0.9930 | 0.8959 |
| **`final5_ensemble`** | **0.9870** | **0.9193** | **0.9309** | **0.9868** | **0.9937** | **0.9003** |
| PeerJ CS-4139 reported (single CNN, 441,925 params) | 0.9867 | — | 0.9254 | — | ~0.994 | — |
| Applied Sciences 2026 reported (different raw-data protocol) | 0.9918 | — | 0.9638 | 0.9919 | — | — |

**5-class ensemble per-class test metrics:**

| Class | Precision | Recall | F1 | Support | PeerJ reported F1 |
|---|---:|---:|---:|---:|---:|
| 0 Normal | 0.9914 | 0.9955 | **0.9934** | 18,118 | 0.9934 |
| 1 Supraventricular ectopic | 0.9065 | 0.8022 | 0.8511 | 556 | 0.8537 |
| 2 Ventricular ectopic | 0.9693 | 0.9606 | **0.9650** | 1,448 | 0.9629 |
| 3 Fusion | 0.8616 | 0.8457 | **0.8536** | 162 | 0.8250 |
| 4 Unknown | 0.9901 | 0.9925 | 0.9913 | 1,608 | 0.9925 |
| Macro average | 0.9436 | 0.9191 | **0.9309** | 21,892 | 0.9254 |

**Interpretation (fair caveats):**
- On the **same Kaggle 5-class test set**, our 2-model `SmallCNN` ensemble is essentially at parity with / slightly above the PeerJ reported headline numbers: accuracy **98.70% vs 98.67%**, macro-F1 **0.9309 vs 0.9254**, Fusion F1 **0.8536 vs 0.8250**, VEB F1 0.9650 vs 0.9629; slightly below on SVEB F1 (0.8511 vs 0.8537) and AUC (~0.9937 vs ~0.994).
- **Parameter efficiency:** our ensemble = 2 × 42,388 = **84,776 parameters** vs PeerJ's 441,925 (5.2× fewer).
- **Protocol differences:** PeerJ uses 5-fold stratified CV + final retrain on 100% of the training CSV for the average best-epoch count, inverse-frequency weighted CE, and within-fold StandardScaler; ours uses 90/10 validation, fourth-root class weights + random oversampling (0.10/0.15), and probability averaging of two models, with the official test untouched during selection. So this is a strong benchmark comparison, not an exact protocol replication.
- **Applied Sciences 2026** cannot be compared directly: it uses raw PhysioNet records with 180-sample windows and its own stratified split/test (21,824), not the Kaggle CSVs. Its reported 99.18% / 0.9638 is higher, but its code is unavailable and its protocol differs; our independent reconstruction matches its architecture (398,469 params) and data counts exactly, while a full training run (~5 h CPU) was not executed.

---

## 4. Summary Comparison (headline numbers)

| Solution | Data / classes | Params | Test accuracy | Test macro-F1 |
|---|---|---:|---:|---:|
| **Ours — 4-class ensemble** (`full_os10`+`full_os15`) | Kaggle CSV, classes 0–3 (20,284 test) | 2 × 42,388 | 98.54% | 0.9059 |
| **Ours — 5-class ensemble** (`full5_os10`+`full5_os15`) | Kaggle CSV, classes 0–4 (21,892 test) | 2 × 42,388 | **98.70%** | **0.9309** |
| PeerJ CS-4139 (Li et al., 2026), reported | Kaggle CSV, 5 classes | 441,925 | 98.67% | 0.9254 |
| PeerJ CS-4139, our reduced smoke run only | reduced subset, 2 epochs | 441,925 | 0.8167 | 0.7819 (not comparable) |
| Applied Sciences 2026 (Elgazzar), reported | raw PhysioNet, 180-sample windows, 5 classes | 398,469 | 99.18% | 0.9638 |
| Applied Sciences reconstruction, smoke only | reduced subset, 1 epoch | 398,469 | 0.5767 | 0.5195 (not comparable) |
| KestrelNet/GoshawkNet community card | Kaggle CSV, 5 classes | 12,756 | 97.2% | F1 0.853 |
| mahdimhz GitHub RF / 1D CNN | Kaggle CSV, 5 classes | — | 97.10% / 95.28% | 0.8586 / 0.8205 |

**Bottom line:** On the exact Kaggle 5-class benchmark, our compact CPU-trained ensemble is slightly ahead of the PeerJ reported result on accuracy (+0.03 pp) and macro-F1 (+0.55 pp), equal on SVEB/Normal, better on Fusion/VEB F1, slightly behind on AUC/SVEB F1, and uses ~5.2× fewer parameters (84,776 vs 441,925). It does **not** beat the Applied Sciences 2026 reported numbers, but those were obtained under a different raw-data protocol and without public code. All 5-class predictions are in `solution_outputs\ensemble\final5_ensemble\predictions.csv`; metrics in `metrics.json`/`report.txt`; models in `solution_outputs\runs\full5_os10\model.pt` and `full5_os15\model.pt`.

---

## 5. Compliance & Licensing

- **Kaggle Heartbeat dataset:** public benchmark; source [shayanfazeli/heartbeat](https://www.kaggle.com/datasets/shayanfazeli/heartbeat); derived from PhysioNet MIT-BIH (Kachuee et al., 2018).
- **Zenodo 16921246:** CC-BY-ND-4.0; checksum verified; byte-identical CSVs to local `data/`.
- **PeerJ CS 4139 article & supplemental files:** CC-BY 4.0; downloaded code/README retained unmodified; smoke copy/notes document our CPU-test changes; original downloaded files untouched.
- **Applied Sciences article:** open access (MDPI); no code released; our independent reconstruction stored separately and labeled as such.
- **PhysioNet MIT-BIH:** downloaded from official PhysioNet archive for verification/reconstruction; keep PhysioNet attribution in any redistribution.

![5-class comparison vs PeerJ](figures/five_class_comparison_peerj.png)

