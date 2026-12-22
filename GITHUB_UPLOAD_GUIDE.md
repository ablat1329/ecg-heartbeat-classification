# GitHub Upload Guide — HeartBeat Project

This project is a mix of small code/docs and very large data/model/external
artifacts. **Do not `git add .` without a `.gitignore`**: several files exceed
GitHub's 100 MB hard limit and the repo would be bloated by third-party data.

A ready-to-use `.gitignore` is included at the project root. It is anchored so
that `deploy/models/` is **kept** while the large legacy `/models/` folder is
ignored.

---

## 1. What to push (recommended public repo)

Curated repo size should be roughly **40–70 MB**; `.gitignore` already excludes
the big items below.

### Definitely push

| Path | Why |
|---|---|
| `README.md` | Main project overview / results |
| `CODE_AUDIT.md` | Code audit findings |
| `requirements.txt` | Top-level dependencies |
| `code/` | **Final pipeline scripts only**: `ecg_deep_solution.py`, `ecg_dl_predict.py`, `ecg_ensemble_eval.py`, `ecg_shap_analysis.py`, `ecg_interpretability_extra.py`, `train_sample_evolution.py`, `plot_cnn_architecture.py` (old `HeartBeat_*.py`, `test.py`, `test2.py` are ignored) |
| `deploy/` | Streamlit app, `inference.py`, bundled final models (`full_os10.pt`, `full_os15.pt` ~0.34 MB total), sample beats, deployment docs |
| `docs/` | Research/audit/interpretability docs + `docs/figures/` (~1.7 MB) |
| `images/` | Final project figures (~0.9 MB) |
| `reproduced_figures/` | Reproduced EDA figures (~1.4 MB) |
| `external_sources/README.md` | Provenance/links/checksums only |
| `data/README.md` | Dataset source, expected files/checksums, counts; **raw CSVs excluded** |
| `.gitignore` | Prevents committing large/sensitive artifacts |
| `GITHUB_UPLOAD_GUIDE.md` | This guide |

### Elementary original code — OMITTED from the public repo

Decision: omit the original/elementary code from the public repository.

`.gitignore` excludes these locally (files remain on disk, just not tracked):
- `/code/HeartBeat_*.py` (`HeartBeat_Darwin.py`, `HeartBeat_Adili.py`, old Streamlit apps)
- `/code/test.py`, `/code/test2.py`
- `/notebooks/` (old exploratory notebooks, treated as original code)

The original scripts concatenated the official train and test CSVs, then
re-split them 80/20; their metrics are not comparable to the final CNN/LLM
official-test results. They are superseded by the final pipeline:
`code/ecg_deep_solution.py`, `code/ecg_dl_predict.py`,
`code/ecg_ensemble_eval.py`, `code/ecg_shap_analysis.py`,
`code/ecg_interpretability_extra.py`, `code/train_sample_evolution.py`,
`code/plot_cnn_architecture.py`, `deploy/`, and `llm_solution/`.

If provenance is ever needed, archive the elementary code separately/privately
rather than mixing it into the public repo.

### `solution_outputs/` — push curated analysis (exclude `cache/`)

Push the small results/analysis files (all except `cache/`, ~24 MB):
- `ensemble/final_ensemble/` and `ensemble/final5_ensemble/` metrics/reports/predictions
- `runs/*/metrics.json`, `report.txt`, `history.csv`, `training_curves.png`, `confusion_matrix.png`
  (the `model.pt` files in `runs/` are optional duplicates of `deploy/models/`; omit if you want a smaller repo)
- `interpretability/` reports + figures + compact CSV/NPZ (optional if size matters)
- `shap/` reports/figures/CSV (optional if size matters)
- `figures/`, `sample_evolution/`, summary reports
- **Exclude** `solution_outputs/cache/` (~79 MB `.npy` files; rebuildable from CSVs)

### `llm_solution/` — push scripts + reports + curated results

**Push all `.py` files and `.md` reports** (`README.md`, `PROMPT_*.md`,
`FULLTEST_V6_REPORT.md`, `V7_NORMAL_GUARD_PROPOSAL.md`, etc.).

Push the small result folders as-is (they total roughly 10 MB):
- `results/`, `results_v2/`, `results_v3/`, `results_v4/`, `results_v5/`, `results_v6/`
- `results_v6_compact_check/`
- `results_fulltest_v6/` (exact rule analysis; keep it — it is useful)
- `results_v7_offline/` (offline v7 proposal; clearly no LLM run)

For **`results_fulltest_v6_llm/`** (62 MB total), push only the summaries:
- `evaluation.json`, `fulltest_llm_report.md`, `fulltest_llm_vs_cnn.png`
- `evaluation_merged.csv`, `llm_predictions.csv`, `llm_vs_rule_mismatches.csv`
- `retrieval_hints.csv`, `ground_truth.csv`, `pilot_manifest.json`, `run_summary.json`
- **Exclude:** `raw/` (~28 MB of prompts/response/token logs), `pilot_cases.txt` (~24 MB), and `batches/` (882 batch JSONs, 2.8 MB; generated/optional)

`.gitignore` handles these exclusions.

---

## 2. Do NOT push (and why)

| Path | Size | Reason |
|---|---:|---|
| `code/HeartBeat_*.py`, `code/test*.py`, `notebooks/` | small | Elementary original code omitted by decision; ignored in `.gitignore` |
| `reports/` | ~8 MB | Old reports/presentation (DOCX/PPTX/PDF) — **local-only for now per decision**; ignored in `.gitignore` |
| `data/*.csv` | ~556 MB (`mitbih_train.csv` 392 MB alone) | Exceeds GitHub 100 MB/file limit; raw third-party data; link/download instead |
| `external_sources/` (except README) | ~900 MB | Third-party code, zips, raw PhysioNet/Zenodo/PeerJ/Applied Sciences material; licenses + size; keep provenance README |
| `models/` (legacy root models) | ~326 MB | `shap_values_ytest.joblib` alone is ~320 MB; `explainer.joblib` 6 MB; final deployable models live in `deploy/models/` |
| `solution_outputs/cache/` | ~79 MB | `.npy` cache rebuildable from training/test CSVs |
| `llm_solution/results_fulltest_v6_llm/raw/` | ~28 MB | Generated raw prompts/responses/token logs; archive separately if needed |
| `llm_solution/results_fulltest_v6_llm/pilot_cases.txt` | ~24 MB | Generated case dump; rebuildable |
| `llm_solution/results_fulltest_v6_llm/batches/` | 2.8 MB / 882 files | Optional audit trail; exclude for a clean repo |
| `__pycache__/`, `*.pyc`, `_call_cwd/`, temp logs, `.env` | small | Junk/secrets |
| `deploy/sample_beats.csv` | 40 KB | **KEEP** — needed for demo |

If you really need to version large data/models, use **Git LFS** (`.gitattributes`)
or a GitHub Release/Zenodo archive — but raw data is better linked to its source
than re-hosted. GitHub blocks any single file >100 MB.

---

## 3. Privacy / hygiene checklist before first push

- **Fix the hardcoded local path** in `llm_solution/run_llm_pilot.py`:

  ```python
  OPENCODE_EXE = Path(r"C:\Users\T14\AppData\Roaming\npm\node_modules\@opencode\cli\bin\opencode.exe")
  ```

  Replace with `shutil.which("opencode")` or an environment variable. Also check
  any other `C:\Users\...` / `D:\HeartBeat_project` paths in docs/scripts; make
  example commands relative where possible.
- Search for secrets before committing: `.env`, API keys, tokens, passwords,
  `ANTHROPIC_API_KEY`, etc. (none should be committed).
- Strip notebook outputs & metadata (`nbstripout notebooks/*.ipynb`); outputs can
  contain absolute paths or large embedded data.
- Review `.docx` / `.pptx` files for author/property metadata and comments; or
  export to PDF before publishing.
- Keep the data attribution/license note (`data/README.md`) and do not relicense
  third-party data/code as your own.
- Confirm `deploy/models/` is still tracked:

  ```powershell
  git check-ignore -v deploy/models/full_os10.pt   # should print nothing (not ignored)
  ```

---

## 4. Suggested first-push commands

```powershell
cd D:\HeartBeat_project
git init
git add .
git status --short
git check-ignore -v data\mitbih_train.csv models\shap_values_ytest.joblib external_sources\zenodo_16921246
# review staged files and total size
git commit -m "feat: consolidated heartbeat ECG classification research repo"
git branch -M main
git remote add origin https://github.com/<your-user>/<repo-name>.git
git push -u origin main
```

After commit:

```powershell
git count-objects -vH
git ls-files | Measure-Object
```

If anything >50 MB appears in `git ls-files`, reconsider before pushing.

---

## 5. Suggested repository README framing

Make the README clear that this repo contains **three distinct layers**:
1. original exploratory code (which concatenated official train+test and re-split),
2. the final CNN solution (official train/test split; 4-class 98.54% / 0.9059 official test),
3. the LLM pilot (v1–v6; v4–v6 retrieval-augmented, not pure LLM; full-test actual LLM 92.16% / 0.7078 macro-F1; v7 offline proposal only).

Also state the key caveat: the Kaggle/MIT-BIH CSVs have no patient IDs, so all
results are beat-level benchmark results, not patient-level clinical validation.
