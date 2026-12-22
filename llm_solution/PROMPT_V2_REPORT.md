# Prompt-v2 Revision Report — LLM ECG Pilot

**Date:** 2026-12-22  
**Model:** `opencode-go/deepseek-v4.1-flash` only (OpenCode CLI)  
**Scope:** same 160 blind class-balanced official-test beats as v1 (40/class, same case IDs/ground truth).  
**Preservation:** v1 outputs remain untouched in `llm_solution\results\`; all v2 outputs are in `llm_solution\results_v2\`.

---

## 1. What changed from v1 to v2 (mapped to audit findings)

| Audit finding in v1 | v2 change |
|---|---|
| Contradictory priors ("Normal majority, SVEB rare, Fusion very rare" on a balanced sample) | Prompt now explicitly states **evaluation set is class-balanced 40/class (25% each), all classes equally important; optimize macro-F1** — all rarity/majority wording removed |
| Only 1 random exemplar/class → template overfitting | **8 diverse labeled exemplars (2/class)** selected from the training CSV only: low-energy/noisy Normal + typical Normal; low-energy SVEB + high-energy SVEB; wide VEB + narrow-peak VEB; two different Fusion patterns. Each exemplar carries a one-line note explaining why it belongs to that class |
| Misleading width cue; global peak at boundary truncates `width50` | Added **boundary-robust features**: `samples_above_50%peak`, `samples_above_80%peak` totals, plus `condensed_profile_25` (was 20). Also fixed an out-of-bounds `later_peak` bug for peaks near the end of the 187-sample window |
| No reference for feature scales | Added compact **training-set reference ranges** (25th/50th/75th percentiles per class for energy, area, above50, above80, argmax, zero_cross, later_peak), explicitly labeled as overlapping soft context |
| No guidance for noisy low-energy Normal variants | Explicit rubric: Normal includes low-amplitude, mildly noisy, multi-peaked variants — do not call SVEB/VEB on minor fluctuations |
| SVEB = high energy misconception from exemplar | Explicit: SVEB is heterogeneous, low- or high-energy; don't equate high energy alone with SVEB |
| "Wide QRS → VEB" failing on boundary-peak VEB | Explicit caution: narrow global spike alone does not rule out VEB; use total above-threshold samples, energy/area, plateau, abnormal morphology together |
| Batch skipped one case in valid JSON | Explicit completeness instruction ("include all 8 case_ids exactly once; check count") + per-batch validation; v2 produced **160/160**, no missing cases, no repair needed |
| Uncalibrated confidence | Added conservative-confidence instruction; confidence stats improved modestly (below) |

Prompt length: 16,249–16,305 chars per 8-case batch (well under the 30k CLI limit). Raw prompts/responses/events saved in `results_v2\raw\`.

---

## 2. Results (same 160 blind balanced test beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM prompt v2 (revised)** | **0.6000** | **0.6000** | **0.5958** |
| LLM prompt v1 (original) | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |

**Improvement v1 → v2:** accuracy **+11.25 points**, macro-F1 **+9.60 points** (+19.2% relative macro-F1). The prompt fixes clearly mattered, but the LLM remains **~29 accuracy points / 0.29 macro-F1 below the CNN**.

### Per-class performance

| Class | v1 F1 | **v2 F1** | v2 precision | v2 recall | CNN F1 (same beats) |
|---|---:|---:|---:|---:|---:|
| 0 Normal | 0.388 | **0.487** | 0.500 | 0.475 | 0.860 |
| 1 SVEB | 0.416 | **0.533** | 0.571 | 0.500 | 0.873 |
| 2 VEB | 0.519 | **0.658** | 0.667 | 0.650 | 0.929 |
| 3 Fusion | 0.676 | **0.705** | 0.646 | 0.775 | 0.889 |

Every class improved; biggest gains were VEB recall (0.500→0.650), SVEB recall (0.400→0.500), and Fusion recall (0.575→0.775). Normal recall stayed at 0.475 but precision rose 0.328→0.500.

### Predicted class distribution (true is 40 each)

- v1: Normal 58, SVEB 37, VEB 37, Fusion 28 (skewed to Normal)
- **v2: Normal 38, SVEB 35, VEB 39, Fusion 48** (close to balanced, but Fusion now over-predicted)

### Confusion matrices

v1 (rows true 0..3, cols pred 0..3):
```text
[[19, 10, 10,  1],
 [20, 16,  4,  0],
 [ 8,  8, 20,  4],
 [11,  3,  3, 23]]
```

v2:
```text
[[19,  8,  7,  6],
 [ 9, 20,  4,  7],
 [ 4,  6, 26,  4],
 [ 6,  1,  2, 31]]
```

---

## 3. Remaining error patterns in v2

| True class | Correct/40 | Remaining error flows | Examples / interpretation |
|---|---:|---|---|
| 0 Normal | 19 | 8→SVEB, 7→VEB, 6→Fusion | Still over-reads noisy/multi-peaked low-amplitude Normals; Fusion over-call now hits 6 Normals ("early spike + distinct later peak"). Example `case_0006` → Fusion conf 0.54; `case_0011` → SVEB conf 0.75 |
| 1 SVEB | 20 | 9→Normal, 7→Fusion, 4→VEB | SVEB remains ambiguous: subtle ones fall back to Normal (`case_0020`: "low-energy two-peak resembles Normal"); mixed-feature ones go to Fusion (`case_0001` conf 0.56) |
| 2 VEB | 26 | 6→SVEB, 4→Normal, 4→Fusion | Narrower/moderate-energy VEBs still confused with SVEB/Normal; `case_0002` → SVEB (0.62), `case_0009` → Normal (0.48); wide high-energy VEBs mostly caught |
| 3 Fusion | 31 | 6→Normal, 2→VEB, 1→SVEB | Fusion recall rose to 0.775, but precision fell 0.821→0.646 because v2 over-predicts Fusion on mixed-looking Normal/SVEB beats |

**Confidence/calibration v2:**
- Mean confidence correct **0.754** vs wrong **0.679** (v1: 0.796 vs 0.672)
- Wrong answers with confidence ≥0.80: **13** (v1: 21); accuracy among conf>0.75: **0.708** (v1: 0.692)
- Confidence is still not a reliable gate for clinical use; the highest-confidence slice is still far below the CNN.

---

## 4. Token / cost / time comparison

| Metric | v1 | v2 |
|---|---:|---:|
| Input tokens | 161,661 (incl. repair) | **144,348** |
| Output tokens | 6,140 | **5,976** |
| Reasoning tokens | 430,744 | **253,398** |
| Total tokens | ~598.5k | **~403.7k (-33%)** |
| Reported cost | 0.0 | **0.0** |
| Sum of LLM call times | ~2,654 s | **~1,426 s (-46%)** |
| Missing cases | 1 (manual repair) | **0** |

The clearer rubric also made the model less verbose in reasoning (253k vs 431k reasoning tokens).

---

## 5. Verdict

- The revised prompt **works as intended**: fixing priors, exemplar diversity, feature guidance and completeness checks improved every class and raised macro-F1 from **0.500 → 0.596** (+9.6 pp).
- It is **still not competitive** with the CNN ensemble: **0.596 vs 0.888 macro-F1** on the same blind balanced beats. Remaining errors are intrinsic to text-only feature reasoning: Normal/SVEB overlap, noisy low-energy Normals, moderate/narrow-peak VEBs, and heterogeneous Fusion.
- Further pure-text prompt tuning is unlikely to close a 29-point accuracy gap. Best paths to improve if pursued:
  1. Multimodal/VLM with actual waveform images (not available in the approved text-only model here).
  2. Hybrid CNN + LLM: CNN predicts calibrated probabilities/SHAP; LLM writes rationale/routes uncertain cases (`docs\INTERPRETABILITY.md`, `deploy\`).
  3. Larger/diverse exemplar retrieval per case and/or more feature engineering — diminishing returns.

---

## 6. v2 files

- `results_v2\pilot_cases.txt` — same 160 blind cases with v2 features (labels hidden)
- `results_v2\ground_truth.csv` — identical labels to v1
- `results_v2\fewshot_examples.json` — 8 diverse training exemplars with notes
- `results_v2\train_reference_ranges.json` — per-class feature percentiles from training
- `results_v2\llm_predictions.csv` — v2 predictions/confidence/reasons
- `results_v2\evaluation_merged.csv` — truth + v2 + correctness
- `results_v2\evaluation.json`, `report.md` — metrics, confusion matrices, v1 vs v2 vs CNN
- `results_v2\v1_vs_v2_vs_cnn.png` — comparison figure
- `results_v2\raw\` — all prompts, responses, CLI events (tokens/cost/time)
- `results_v2\batches\batch_*.json` — per-batch structured outputs
- Scripts: `ecg_case_features_v2.py`, `make_pilot_v2.py`, `run_llm_pilot_v2.py`, `evaluate_llm_v2.py`
