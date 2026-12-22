# Full 4-Class Official Test Set — v6 Rule and Actual LLM Run

**Date:** 2026-12-22  
**Scope:** full official test split, 4-class task (class 4 / Q unknown/paced excluded as everywhere else in the 4-class project): **20,284 beats**  
(Full test CSV has 21,892 rows including 1,608 class-4 beats. Training set is not included because the retrieval index is built from training beats; evaluating on training would be trivial self-matching.)

**Methods evaluated on all 20,284 beats:**

1. **Actual LLM full run:** `opencode-go/deepseek-v4.1-flash` via the installed OpenCode CLI on every beat, using a compact version of the v6 waveform-authoritative rule prompt (same deterministic decision rule, no static exemplars/reference tables, ~22 cases per call). **20,284/20,284 valid predictions, 0 missing, 882 calls, 10 workers, 1,240 s wall time, cost 0.**
2. **v6 deterministic rule (computed directly in Python):** exact rule arithmetic, retained as a separate result in `results_fulltest_v6\`.
3. **Retrieval-only baselines:** waveform cosine kNN11 and summary-feature kNN11.
4. **CNN ensemble:** the project's supervised ensemble on the same filtered test beats.

**Rule details:** `wave_top` = argmax of distance-weighted 11-NN class votes using cosine distance on the raw normalized 187-sample waveform (training pool only: 10,864 beats from the official training CSV). Default prediction = `wave_top`; only exception: if `wave_max < 0.60` AND `wave_margin < 0.25` AND `summary_max >= 0.90`, predict the summary-feature kNN11 top class. No test labels were used in retrieval or rules.

---

## 1. Headline metrics (20,284 beats, natural distribution)

| Method | Accuracy | Balanced accuracy | Macro-F1 | Weighted F1 |
|---|---:|---:|---:|---:|
| **LLM actual full-test run (compact v6 rule)** | **0.9216** | **0.8669** | **0.7078** | — |
| v6 deterministic rule (computed) | 0.9207 | 0.8656 | 0.7049 | — |
| Waveform cosine kNN11 alone | 0.9190 | 0.8674 | 0.7030 | — |
| Summary-feature kNN11 alone | 0.8515 | 0.7942 | 0.5687 | — |
| CNN ensemble | **0.9854** | **0.8964** | **0.9059** | — |

True class mix: Normal 18,118 (89.32%), SVEB 556 (2.74%), VEB 1,448 (7.14%), Fusion 162 (0.80%).

**On the full natural-distribution test set, the actual LLM run does NOT beat the CNN.** CNN leads by **+6.38 accuracy points**, **+2.95 balanced-accuracy points**, and **+19.81 macro-F1 points**. The earlier 160-beat balanced pilot (compact LLM 90.62% vs CNN 88.75%) was a class-balanced stress test; it did not predict full-test ranking.

### Actual LLM vs deterministic rule

| Metric | Value |
|---|---:|
| Valid LLM predictions | 20,284 / 20,284 |
| Agreement with deterministic rule | 20,252 / 20,284 = **99.84%** |
| Accuracy on cases where LLM = rule | 0.9218 |
| Cases where LLM differs from rule | 32 |
| Accuracy on the 32 differences | 0.750 (24 correct, 8 wrong) |
| LLM right / rule wrong on differences | 24 |
| LLM wrong / rule right on differences | 6 |
| Both wrong on differences | 2 |

The LLM's small edge over the computed rule (+0.09 accuracy points, +0.29 macro-F1 points) comes from 32 cases where waveform votes were near 0.50 ties and the model resolved them differently; net +18 cases. Most differences are rounding/tie-breaking on split votes, not ECG reasoning. The model is effectively relaying the rule.

### Run cost / time (actual LLM full run)

| Metric | Value |
|---|---:|
| Batches / LLM calls | 882 (~22 beats per call) |
| Workers | 10 |
| Wall time | **1,240 s (~20.7 min)** |
| Sum of call times | 12,318.7 s |
| Input tokens | 12,792,174 |
| Output tokens | 696,118 |
| Reasoning tokens | 1,647,490 |
| Total tokens | ~15.14 million |
| Reported cost | **0.0** |
| Missing predictions | **0** |

Why v6's accuracy is still 92.16%: 89.3% of test beats are Normal, and the LLM gets 16,760/18,118 Normal right (92.5% recall). But **minority-class precision is low** because v6 over-predicts SVEB, VEB and Fusion relative to natural prevalence.

---

## 2. Per-class precision / recall / F1

| Class | Test n | LLM precision | LLM recall | **LLM F1** | CNN precision | CNN recall | CNN F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Normal (0) | 18,118 | 0.992 | 0.925 | **0.957** | 0.992 | 0.994 | 0.993 |
| SVEB (1) | 556 | 0.400 | 0.768 | **0.526** | 0.880 | 0.793 | 0.834 |
| VEB (2) | 1,448 | 0.685 | 0.948 | **0.795** | 0.961 | 0.965 | 0.963 |
| Fusion (3) | 162 | 0.415 | 0.827 | **0.553** | 0.833 | 0.833 | 0.833 |
| **Macro-F1** | 20,284 | | | **0.7078** | | | **0.9059** |

Predicted class totals:
- Actual LLM: Normal 16,891 / SVEB 1,068 / VEB 2,002 / Fusion 323
- v6 rule: Normal 16,873 / SVEB 1,075 / VEB 2,009 / Fusion 327
- True: Normal 18,118 / SVEB 556 / VEB 1,448 / Fusion 162

LLM over-calls: SVEB **1.92x** true count (precision 0.400), VEB **1.38x** (precision 0.685), Fusion **1.99x** (precision 0.415); Normal under by 1,227 beats (recall 0.925). This over-calling comes from the balanced-ish retrieval pool design (all 2,223 SVEB, all 641 Fusion, 4,000 Normal and 4,000 VEB from training) plus distance-weighted voting.

### Actual LLM confusion matrix (rows true 0..3, cols pred 0..3)

```text
[[16760,   628,   573,  157],
 [   86,   427,    40,    3],
 [   34,    13,  1372,   29],
 [   11,     0,    17,  134]]
```

- Normal: 16,760 correct; 628 SVEB, 573 VEB, 157 Fusion.
- SVEB: 427 correct; 86 Normal, 40 VEB, 3 Fusion.
- VEB: 1,372 correct; 34 Normal, 13 SVEB, 29 Fusion.
- Fusion: 134 correct; 11 Normal, 17 VEB.

CNN confusion matrix:

```text
[[18014,    58,    38,     8],
 [  109,   441,     5,     1],
 [   32,     1,  1397,    18],
 [   12,     1,    14,   135]]
```

---

## 3. Rule vs retrieval baselines on full test

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| Waveform cosine kNN11 | 0.9190 | 0.8674 | 0.7030 |
| v6 rule (wave + 1 summary rescue) | 0.9207 | 0.8656 | 0.7049 |
| **Actual LLM full run** | **0.9216** | **0.8669** | **0.7078** |
| Summary kNN11 | 0.8515 | 0.7942 | 0.5687 |
| CNN ensemble | 0.9854 | 0.8964 | 0.9059 |

- The rescue condition triggered on **310** cases in the rule evaluation and changed **126** predictions.
- Rule vs waveform agreement: **99.38%**.
- The actual LLM matched the rule on **99.84%** of all 20,284 cases.
- The marginal rescue/tie-breaking effects remain small; none changes the ranking versus the CNN.

---

## 4. Interpretation

1. **The full-test metrics settle the pilot question:** neither the v6 rule nor the actual LLM beats the CNN. The pilot win was a balanced-sampling effect: on 25% per class the retrieval system looked strong; on the natural 89% Normal test set its minority precision collapses and macro-F1 is 0.708 vs 0.906 for the CNN.
2. **Accuracy is misleading on this imbalanced test set.** Always-Normal gets ~89% accuracy; the LLM's 92.16% is only ~3 pp above it, while macro-F1 is 0.708. The CNN's 98.54% accuracy and 0.906 macro-F1 are both far higher.
3. **The actual LLM outputs confirm the rule analysis, not a new LLM capability:** 99.84% agreement with the deterministic rule; all differences are 32 near-tie cases. This is a retrieval system wrapped by an LLM, not LLM ECG interpretation.
4. **The CNN is much better calibrated to natural prevalence** (predicted 18,167 / 501 / 1,454 / 162 vs true 18,118 / 556 / 1,448 / 162) and better on every minority class.
5. **Near-duplicate train/test beats inflate retrieval.** Raw-waveform nearest-neighbor cosine distances are near zero for many beats (same MIT-BIH records/patients across splits). Even the 92% LLM/rule result does not imply patient-level generalization. The best strict text-only LLM result remains v3 at 63.75% / 0.6323 on the balanced pilot.
6. **Class 4 is excluded.** A 5-class system would need class-4 retrieval/prompt definitions and re-evaluation on all 21,892 test beats.

---

## 5. Files

- `FULLTEST_V6_REPORT.md` - this report
- **Actual LLM full run (`results_fulltest_v6_llm\`):**
  - `evaluation.json` - full metrics for actual LLM, rule, waveform kNN, summary kNN, CNN; per-class; agreement; confusion matrices
  - `fulltest_llm_report.md` - compact report
  - `fulltest_llm_vs_cnn.png` - confusion matrices figure
  - `evaluation_merged.csv` - per-beat predictions/true/confidence/reason merged with rule and CNN
  - `llm_vs_rule_mismatches.csv` - the 32 cases where LLM differed from the rule
  - `llm_predictions.csv` - 20,284 LLM predictions
  - `run_summary.json` - tokens, time, batches, cost
  - `raw\` (prompts, responses, token logs) and `batches\` (882 batch result JSONs)
  - `ground_truth.csv`, `retrieval_hints.csv`, `pilot_manifest.json`
- **Exact rule analysis (`results_fulltest_v6\`):**
  - `evaluation.json`, `fulltest_predictions.csv`
- Scripts:
  - `build_fulltest_llm_data.py` - builds full-test retrieval hints/cases
  - `run_fulltest_llm.py` - actual LLM full-test runner (compact rule prompt, batching, retries, missing repair)
  - `evaluate_fulltest_llm.py` - actual LLM evaluation vs rule/CNN
  - `fulltest_v6_rule_eval.py` - exact rule evaluation
