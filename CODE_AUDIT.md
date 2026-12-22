# Code Audit — `D:\HeartBeat_project`

**Date:** 2026-12-19  
**Environment:** Windows 11, Anaconda Python 3.12.3, 8 cores, 16.9 GB RAM, no GPU.  
**Key packages installed:** numpy 1.26.4, pandas 2.2.2, matplotlib 3.9.2, seaborn 0.13.2, scipy 1.13.1, scikit-learn 1.6.1, joblib 1.4.2, xgboost 3.0.2, shap 0.48.0, streamlit 1.37.1, tensorflow 2.19.0, keras 3.10.0, imblearn 0.13.0, tpot 1.1.0, umap 0.5.7, torch 2.9.0+cpu.

**Rules followed:** no existing figures in `images/` were overwritten; reproduced figures were written to the new folder `reproduced_figures/`. Original timestamps were restored on files that received minimal fixes.

---

## 1. Fixes Applied During the Audit

| File | Problem found | Minimal fix | Verification |
|---|---|---|---|
| `code/HeartBeat_Adili.py` | `KeyError: 'Classe'` at section 4: CSV read with `header=None` and column names not assigned, then code accesses `df_mitbih_train['Classe']` / `df_mitbih_test['Classe']`. Script could not run top-to-bottom. | Assigned the same column names used in `HeartBeat_Darwin.py` (`del1…del187, Classe`) on both MIT-BIH train/test reads. Timestamp restored. | EDA sections 0–16 now run cleanly; 9 figures reproduced. |
| `notebooks/LSTM.CNN.ipynb` | (1) `tf.keras.callbacks...` used but `tensorflow` was never imported (`NameError: tf`). (2) 2-D arrays fed to `Conv1D`/LSTM, which require 3-D `(batch, steps, channels)`. | Added `import tensorflow as tf`; reshaped `X_train1` after ADASYN and `X_test1` before prediction to `(n, 187, 1)`. Timestamp restored. | Smoke-tested on reduced copy (1,200 train rows, ADASYN {1:150, 3:100}, 2 epochs): executes all cells without error in 58 s. Full 50-epoch training on full data not run (CPU prohibitive). |

No other undefined names or syntax errors were found. `pyflakes` findings in other files were only unused imports/formatting warnings.

---

## 2. Streamlit Apps — All Passed (headless `AppTest`)

Every sidebar/radio section and every selectbox / number-input branch was exercised via `streamlit.testing.v1.AppTest`; no exceptions occurred.

| App | Result | Details |
|---|---|---|
| `HeartBeat_streamlit_Adili_Final.py` | PASS | 9 radio sections OK; 6 models × resampling options OK; DNN/CNN/LSTM choices OK; SHAP Class 0/Class 3 OK; row indices 0, 26, 8043, 20280, 20281 OK (probabilities computed). Loads joblib models from `models/`. |
| `HeartBeat_streamlit_Adili_FinalX.py` | PASS | All 9 sections OK (interactive SHAP row input is commented out in this variant). |
| `HeartBeat_streamlit.py` | PASS | All 11 sections OK, including `Class 0`/`Class 3` selectbox. |
| `test.py` | PASS | All 3 sections OK. |
| `test2.py` | PASS | Both pages (Confusion Matrix, t-SNE Visualization) OK. |

Notes (non-blocking):
- `use_column_width=True` is deprecated in Streamlit 1.37 (emits deprecation warnings in browser but works).
- `HeartBeat_streamlit_Adili_Final.py` has a duplicate/near-duplicate `HeartBeat_streamlit_Adili_FinalX.py` earlier variant; both work.
- No Streamlit script writes any figure/model files.

---

## 3. Python Scripts

| Script | Status | Notes |
|---|---|---|
| `HeartBeat_streamlit.py` | PASS | `AppTest` all sections. |
| `HeartBeat_streamlit_Adili_Final.py` | PASS | `AppTest` all sections; confirmed loads `models/shap_values_ytest.joblib` & `models/explainer.joblib` and reads `images/*.png`. |
| `HeartBeat_streamlit_Adili_FinalX.py` | PASS | `AppTest` all sections. |
| `test.py`, `test2.py` | PASS | `AppTest` all sections/pages. |
| `HeartBeat_Darwin.py` | EDA PASS; modelling not run | Reads CSVs without `header=None` and then assigns column names — works, but first row of each CSV becomes header and is lost (minor data-loss difference vs `HeartBeat_Adili.py`; documented, not changed). EDA sections 0–16 ran cleanly with 9 figures reproduced. Modelling sections contain heavy training (hours on CPU) and were not executed end-to-end. |
| `HeartBeat_Adili.py` | EDA PASS after fix; modelling not run | Fixed `Classe` KeyError. EDA sections 0–16 ran cleanly with 9 figures reproduced. Modelling sections 17–74 include SMOTE/ADASYN/KMeansSMOTE/SVMSMOTE, RF grid/random search, 5-fold CV with 500 trees, AdaBoost, XGBoost, TPOT (10-min cap) and TensorFlow DNN 500 epochs + CNN 30 epochs — not executed end-to-end (CPU hours); static analysis passed with no undefined names. |
| `ecg_deep_solution.py` | NEW — PASS | New deep-learning solution script for the imbalanced dataset; tested on dev runs and full training (see `docs/DEEP_LEARNING_SOLUTION.md`). |

---

## 4. Notebooks

| Notebook | Status | Notes / reproduced figures |
|---|---|---|
| `test_backdiff_encoding.ipynb` | FULL PASS | Executed in 11.9 s; no figures (text-only demo). |
| `test_gradient_descent.ipynb` | FULL PASS | Executed in 5.8 s; 2 figures reproduced (`reproduced_figures/test_gradient_descent/`). |
| `Untitled.ipynb` | FULL PASS | Executed in 10.2 s; 2 figures reproduced (`reproduced_figures/Untitled/`). |
| `load_data_firstLook.ipynb` | FULL PASS | Executed in 18.7 s; 10 figures reproduced (`reproduced_figures/load_data_firstLook/`). Data shapes: train (87554, 188), test (21892, 188), ptbdb_normal (4046, 188), ptbdb_abnormal (10506, 188). The last reproduced figure matches the existing `images/DataVis_ECG.png` size (130,378 bytes). |
| `LSTM.CNN.ipynb` | FIXED + SMOKE PASS | Fixed missing `tf` import and 3-D reshape (see Section 1). Reduced smoke run passed in 58 s. Full run not performed (ADASYN + 50 epochs on ~100k beats; original stored outputs show ~349 s/epoch on the author's machine). |
| `svm_0.ipynb` | STATIC PASS; heavy fit not run | RBF `SVC` on ~87k training beats × 187 features is computationally infeasible on this CPU (quadratic+ time/memory). Data loading/splitting logic verified; no undefined names. |
| `knn_0.ipynb` | STATIC PASS; heavy cells not run | Includes UMAP on 22k test beats, t-SNE on 87k train beats, KNN predict with 87k training references, XGBoost + SHAP on 22k — hours of compute. No syntax/undefined-name errors. |
| `knn_0_trim10.ipynb` | STATIC PASS; heavy cells not run | Same as above with 176 features. |
| `SHAP_analysis_XGboost.ipynb` | STATIC PASS; heavy cells not run | UMAP/t-SNE heavy; **caution:** cell 27 (`joblib.dump`) would overwrite `models/explainer.joblib` and `models/shap_values_ytest.joblib` if re-run in place — intentionally not executed. No undefined names. |

All notebooks containing `joblib`/CSV paths were verified to use the new `DATA_DIR` / `MODELS_DIR` bootstrap and no old `C:\Users\Surface`/`C:\Users\T14\AA_DS_Heartbeat` paths remain in code cells (one old path remains only inside a stored warning output in `LSTM.CNN.ipynb`, not code).

---

## 5. Reproduced Figures (new, non-destructive)

Location: `D:\HeartBeat_project\reproduced_figures\`

| Folder | Figures | Source |
|---|---:|---|
| `load_data_firstLook/` | 10 PNG | Full notebook execution |
| `test_gradient_descent/` | 2 PNG | Full notebook execution |
| `Untitled/` | 2 PNG | Full notebook execution |
| `HeartBeat_Adili_EDA/` | 9 PNG | Script EDA sections 0–16 |
| `HeartBeat_Darwin_EDA/` | 9 PNG | Script EDA sections 0–16 |

Existing `images/` folder untouched (hashes unchanged).

---

## 6. Bottom Line

- **Streamlit presentation layer:** fully re-runnable without errors on this machine (all sections/controls tested).
- **Lightweight notebooks + EDA sections of both scripts:** fully re-runnable; figures reproduced into a new folder.
- **Two real blockers fixed:** `HeartBeat_Adili.py` missing column assignment (`KeyError`) and `LSTM.CNN.ipynb` missing `tf` import / 2-D inputs to Conv1D.
- **Heavy model-training notebooks/scripts** (`svm_0`, `knn_0*`, `SHAP_analysis_Xgboost`, modelling sections of `HeartBeat_Adili/Darwin`, full `LSTM.CNN`): syntactically valid and path-correct, but full re-execution on 8 CPU cores would take hours to days; not run end-to-end in this audit. Use the new lightweight `code/ecg_deep_solution.py` for a CPU-feasible deep-learning workflow.
