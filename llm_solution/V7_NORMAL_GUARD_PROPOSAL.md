# v7 Proposal — Normal-Protective Guard (Offline Only)

**Status: DOCUMENTED PROPOSAL — NOT RUN THROUGH THE LLM.**  
No v7 LLM calls were made, no `results_v7\` folder exists, and no previous run was modified. The numbers below are an **offline projection** made by applying the proposed guard to the saved actual v6 full-test LLM predictions (20,284 beats). Reproducible artifacts are in `results_v7_offline\`.

**Date:** 2026-12-22  
**Model referenced:** `opencode-go/deepseek-v4.1-flash` (v6 actual full-test run only).  
**Test set:** official 4-class test set, 20,284 beats (class 4 excluded), same as the CNN full-test evaluation.

---

## 1. Problem observed in the actual v6 full-test run

Two different things are often both called "class-0 false positives"; we separate them:

| Direction | Count | Interpretation |
|---|---:|---|
| Predicted Normal (0) but true class != 0 | **131** | Normal precision is **0.992** — class-0 predictions are very precise. |
| True Normal (0) but predicted abnormal (1/2/3) | **1,358** | **7.5%** of all 18,118 Normal beats; this is the real error mass. |

Breakdown of the 1,358 Normal beats called abnormal:
- Normal → SVEB: **628**
- Normal → VEB: **573**
- Normal → Fusion: **157**

The model is biased **against** Normal on the natural test distribution: it predicted 16,891 Normal vs 18,118 true, while over-predicting SVEB (1,068 vs 556, 1.92x), VEB (2,002 vs 1,448, 1.38x), and Fusion (323 vs 162, 1.99x).

### 1.1 Relationship found

1. **Source is retrieval, not prompt wording.** Of the 1,358 Normal→abnormal errors, **1,353 (99.6%) are also flagged as abnormal by the deterministic v6 rule**, and 1,326 directly follow the waveform retrieval vote. The LLM matched the rule on 99.84% of all test beats. Rewording the prompt without changing the rule will not fix these errors.
2. **The retrieval index is balanced-ish, while the natural test set is 89.3% Normal.** Nearest-neighbor votes therefore over-call minority classes near class boundaries.
3. **Summary retrieval often disagrees with the abnormal call** on exactly these Normal beats:

| Error type | n | Waveform retrieval says same abnormal class | Summary retrieval says Normal | Both channels agree on abnormal |
|---|---:|---:|---:|---:|
| Normal → SVEB | 628 | 615 / 628 | 343 / 628 | 34.4% |
| Normal → VEB | 573 | 546 / 573 | 224 / 573 | 44.5% |
| Normal → Fusion | 157 | 153 / 157 | 84 / 157 | 28.0% |

4. **Feature signatures differ by error type** (means of true Normal beats):

| Group | Energy | width50 | above50 | threshold crossings | early energy share |
|---|---:|---:|---:|---:|---:|
| Normal correct | 13.35 | 6.59 | 14.40 | 7.14 | 0.45 |
| Normal → SVEB | 13.21 | 3.47 | 11.13 | 5.44 | 0.52 |
| Normal → VEB | **23.09** | **15.95** | **31.98** | **4.47** | 0.41 |
| Normal → Fusion | **7.58** | **3.19** | 6.87 | 5.09 | **0.56** |

- Normal → VEB errors are wide/high-energy Normal (likely bundle-branch-block) beats close to VEB neighbors.
- Normal → SVEB errors are narrower, lower-crossing, earlier-energy beats near SVEB neighbors.
- Normal → Fusion errors are low-energy, early-peak, low-width beats near Fusion neighbors.

---

## 2. Proposed v7 rule

Keep all v6 class definitions, feature definitions, retrieval channels, exemplars/reference context (if using the full prompt), and JSON schema. Change only the decision rule by adding a **Normal-protective guard after the existing v6 rule**.

```text
STEP 1 — v6 base rule:
  wave_top    = class with the highest waveform_retrieval vote
  wave_max    = that highest waveform vote
  wave_margin = highest minus second-highest waveform vote
  sum_top     = class with the highest summary_retrieval vote
  sum_max     = that highest summary vote

  D = wave_top
  if wave_max < 0.60 AND wave_margin < 0.25 AND sum_max >= 0.90:
      D = sum_top

STEP 2 — NORMAL GUARD:
  if D != 0 (Normal)
  AND sum_top == 0 (Normal)
  AND wave_max < 0.80:
      D = 0 (Normal)

Output D. Do not override for any other reason.
```

Recommended threshold: **`wave_max < 0.80`**. Other thresholds are documented below as trade-offs. Optional output guidance: when the guard fires, use confidence 0.55–0.70 and a reason such as `"Normal guard: summary Normal + weak waveform (<0.80)"`.

### Why this guard

- It only moves predictions **toward Normal**, never away from Normal.
- It uses both independent evidence channels: the summary view says Normal, and the waveform vote is not very strong (<0.80).
- It directly addresses the observed pattern: summary retrieval says Normal on 343/628 Normal→SVEB, 224/573 Normal→VEB, 84/157 Normal→Fusion errors, while the waveform vote is sometimes not decisive.
- It is designed for the **natural-prevalence full test set** (89.3% Normal). It is **not** recommended for the class-balanced 40/class pilot, where it would hurt macro-F1/balanced accuracy.

---

## 3. Offline projected results

**Method:** start from the saved actual v6 LLM full-test predictions, apply the guard using saved `summary_retrieval` and `waveform_retrieval` values, and recompute metrics. **No v7 LLM calls.**

### 3.1 Recommended threshold `wave_max < 0.80`

| Metric | v6 actual LLM | v7 guard projected (offline) |
|---|---:|---:|
| Accuracy | 0.9216 | **0.9446** |
| Balanced accuracy | 0.8669 | 0.8483 |
| Macro-F1 | 0.7078 | **0.7618** |
| Normal recall | 0.925 | **0.954** |
| Normal errors (true 0 → pred !=0) | 1,358 | **827** |
| Cases changed | — | 611 (all abnormal → Normal) |

Per-class:

| Class | v6 F1 | v7 guard F1 | v7 P | v7 R |
|---|---:|---:|---:|---:|
| Normal | 0.957 | **0.971** | 0.988 | 0.954 |
| SVEB | 0.526 | **0.593** | 0.516 | 0.698 |
| VEB | 0.795 | **0.834** | 0.755 | 0.932 |
| Fusion | 0.553 | **0.649** | 0.541 | 0.809 |

Projected v7 confusion matrix (rows true 0..3, cols predicted 0..3):

```text
[[17291,   353,   391,   83],
 [  135,   388,    31,    2],
 [   61,    11,  1350,   26],
 [   15,     0,    16,  131]]
```

### 3.2 Threshold trade-offs (offline, actual v6 LLM base)

| Guard threshold | Changed | Accuracy | Balanced acc | Macro-F1 | Normal errors | Normal recall |
|---|---:|---:|---:|---:|---:|---:|
| v6 (no guard) | 0 | 0.9216 | 0.8669 | 0.7078 | 1,358 | 0.925 |
| `wave_max < 0.75` | 570 | 0.9434 | 0.8506 | 0.7585 | 860 | 0.953 |
| **`wave_max < 0.80` (recommended)** | **611** | **0.9446** | **0.8483** | **0.7618** | **827** | **0.954** |
| `wave_max < 0.85` | 671 | 0.9467 | 0.8457 | 0.7670 | 776 | 0.957 |

Trade-off summary: the guard improves accuracy and macro-F1 and improves every class F1, but it lowers balanced accuracy by ~1.9 points and reduces SVEB/VEB/Fusion recall slightly because some true minority beats are moved to Normal. This is the expected cost of correcting the minority over-call bias on a 89%-Normal test stream.

---

## 4. If v7 is run later (not done now)

A real v7 run would require:
1. A new prompt file with the Step 2 Normal guard in the decision rule (v6 cases/retrieval hints can be reused; no new retrieval needed).
2. New output folder `results_v7\` — do not overwrite `results_v6\`, `results_fulltest_v6\`, or `results_fulltest_v6_llm\`.
3. Full-test LLM run on the same 20,284 beats: compact prompt, ~22 cases/call, 882 calls, 10 workers, ~20–21 min, cost 0 in the previous run.
4. Evaluate actual v7 LLM predictions against v6 and the CNN; compare with the offline projection above.

**Not performed per current instruction. No v7 LLM calls were made.**

---

## 5. Caveats

- **Offline projection only:** the table applies the guard deterministically to saved v6 predictions; actual LLM v7 behavior may differ slightly (v6 LLM differed from its rule on 32/20,284 cases).
- **Threshold chosen on the same test set:** `0.80` and alternative thresholds were inspected on the full 20,284 test hints, so v7 numbers are benchmark-tuned and optimistic. A held-out or patient-level dataset is needed for unbiased evaluation.
- **Balanced accuracy / fairness trade-off:** v7 trades some minority recall for fewer Normal-as-abnormal errors. It is appropriate for the natural prevalence test, not for a balanced stress test.
- **Underlying limits unchanged:** retrieval pool is balanced-ish; near-duplicate train/test beats remain; class 4 excluded; beat-level not patient-level.

---

## 6. Files

- `V7_NORMAL_GUARD_PROPOSAL.md` — this document
- `analyze_normal_guard_v7.py` — reproducible offline analysis script (no LLM calls)
- `results_v7_offline\`:
  - `v7_offline_eval.json` — base v6 metrics, guard metrics at thresholds 0.75/0.80/0.85, per-class, confusion matrices
  - `v7_offline_predictions.csv` — per-beat v6 prediction, v7 guard prediction (0.80), and whether the guard changed it
  - `normal_error_relationship.json` — Normal-error counts, retrieval/summary disagreement stats, feature means
  - `normal_error_feature_means.csv` — feature means for Normal correct vs Normal → SVEB/VEB/Fusion
- Actual v6 full-test reference (unchanged): `results_fulltest_v6_llm\` and `FULLTEST_V6_REPORT.md`
