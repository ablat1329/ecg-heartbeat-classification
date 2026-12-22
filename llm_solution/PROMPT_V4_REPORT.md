# Prompt v4 (Retrieval-Augmented) — Revision, Results, and Error Analysis

**Date:** 2026-12-22  
**Model:** `opencode-go/deepseek-v4.1-flash` only (installed OpenCode CLI; no other model, no Anthropic API).  
**Benchmark:** the same 160 blind, class-balanced official-test beats as v1-v3 (40 per class, same case IDs and hidden labels).  
**Preservation:** v1 = `results\`, v2 = `results_v2\`, v3 = `results_v3\`, v4 = `results_v4\`. No earlier outputs were overwritten.

---

## 1. Headline

| Version | Accuracy | Balanced accuracy | Macro-F1 | Predicted N/S/V/F | Missing |
|---|---:|---:|---:|---|---:|
| v1 original | 0.4875 | 0.4875 | 0.4998 | 58 / 37 / 37 / 28 | 1 (repaired) |
| v2 first revision | 0.6000 | 0.6000 | 0.5958 | 38 / 35 / 39 / 48 | 0 |
| v3 scientific-audit revision (text-only) | 0.6375 | 0.6375 | 0.6323 | 42 / 31 / 45 / 42 | 0 |
| Retrieval-only kNN11 baseline | 0.8000 | 0.8000 | 0.8008 | 51 / 33 / 46 / 30 | - |
| **v4 retrieval-augmented LLM** | **0.8125** | **0.8125** | **0.8122** | **48 / 34 / 45 / 33** | **0** |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 | - | - |

**v4 is a retrieval-augmented prompt, not a text-only prompt.** It adds, per blind case, nearest-neighbor retrieval clues computed from the official **training** split only: 3 nearest training beats and distance-weighted class votes from the 11 closest training beats in a standardized 10-feature space (10,864 training beats). No test labels enter the prompt or retrieval index.

v4 reaches **81.25% accuracy / 0.8122 macro-F1**, +17.5 accuracy points and +18.0 macro-F1 points over v3. On paired cases, v3 -> v4 fixed **36** errors and broke **8** (exact McNemar p < 0.001). The 95% Wilson interval on 81.25% (n=160) is roughly +/-6 percentage points. v4 is still **7.5 accuracy points / 0.0755 macro-F1 below the CNN ensemble**.

**Key finding:** most of the v4 gain comes from the retrieval channel, not from new LLM morphology reasoning. v4 agrees with the retrieval-only kNN11 prediction on **152/160** cases (95%). When they agree, accuracy is 82.9%; when the LLM overrides retrieval (8 cases), it is right on 4, wrong on 2 where retrieval was right, and both are wrong on 2 - a net gain of only **+2 cases over kNN11** (130 vs 128 correct). The 10-feature summary already contains enough signal for simple nearest-neighbor retrieval to reach 80%; earlier text-only LLM versions were underusing those features.

---

## 2. What changed in v4

| Component | v3 | v4 |
|---|---|---|
| Numeric case features | v3 precise names | identical v3 feature text |
| Static exemplars | 9 (3 Normal, 2 SVEB, 2 VEB, 2 Fusion) | **12** (4 Normal, 3 SVEB, 3 VEB, 2 Fusion) from training only |
| Normal examples | narrow, very wide BBB, low-energy noisy | + **moderate/high-energy multi-peaked Normal** (energy 22.8, above50 26) targeting Normal -> SVEB errors |
| SVEB examples | low-energy, high-energy narrow | + **wide/high-energy aberrated SVEB** (energy 37.2, above50 56, width50 48) targeting SVEB -> VEB errors |
| VEB examples | wide, narrow-peak | + **early-peak + later-wave VEB** (energy 12.3, above50 10, argmax 0, late peak 0.89) targeting VEB -> Fusion errors |
| Fusion examples | classic early+later, second early+later | classic early+later + **later-dominant high-energy Fusion** (energy 26.5, above50 43, argmax 80) |
| Per-case retrieval | none | `training_retrieval: nearest3=[...]; knn11_weighted_votes: Normal=..., SVEB=..., VEB=..., Fusion=...` |
| Prompt rule | no retrieval | treat retrieval as strong training evidence; start from a clear vote maximum (>=0.45, margin >=0.15), override only on clear morphology/ontology contradiction |

Retrieval details:
- Features standardized on the training pool: `sum_of_squares_energy`, `amplitude_sum`, `width50`, `above50`, `above80`, `sign_changes_across_0.1_threshold`, `max_after_peak`, `early`, `mid`, `late` energy shares (10 features; `argmax` excluded because leave-one-out tests showed slightly better retrieval without it).
- `nearest3` = three closest training beats by Euclidean distance, with class and distance.
- `knn11_weighted_votes` = distance-weighted (1/d) class fractions among the 11 nearest training beats.
- Index = stratified random training pool from `results_v2\train_feature_pool.csv`: 4,000 Normal, 2,223 SVEB, 4,000 VEB, 641 Fusion (all official training CSV; no test beats).

Prompt length is 29,956-30,093 characters per 8-case batch (under the 40k runner guard). Raw prompts/responses/events are in `results_v4\raw\`; retrieval lines are in `results_v4\retrieval_hints.csv`.

---

## 3. v4 results

### 3.1 Per-class performance

| Class | v4 precision | v4 recall | **v4 F1** | kNN11 F1 | kNN11 recall | v3 F1 | CNN F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.729 | 0.875 | **0.795** | 0.769 | 0.875 | 0.537 | 0.860 |
| 1 SVEB | 0.794 | 0.675 | **0.730** | 0.740 | 0.675 | 0.507 | 0.873 |
| 2 VEB | 0.800 | 0.900 | **0.847** | 0.837 | 0.900 | 0.729 | 0.929 |
| 3 Fusion | 0.970 | 0.800 | **0.877** | 0.857 | 0.750 | 0.756 | 0.889 |

Fusion is now the best class (F1 0.877, precision 0.970, only one false positive) and close to the CNN (0.889). Every class improved over v3: Normal +0.258 F1, SVEB +0.223, VEB +0.118, Fusion +0.121. The remaining gap to CNN is largest for SVEB (0.730 vs 0.873) and Normal (0.795 vs 0.860).

### 3.2 Confusion matrix and flows

v4 (rows true 0..3, columns predicted 0..3):

```text
[[35,  4,  1,  0],
 [10, 27,  2,  1],
 [ 2,  2, 36,  0],
 [ 1,  1,  6, 32]]
```

30 total errors:

| True class | Correct/40 | Error flows | Main pattern |
|---|---:|---|---|
| Normal | 35 | 4 SVEB, 1 VEB | Nearly solved; 4 multi-peaked Normals still called SVEB. Correct vs error feature means are similar (energy 13.7 vs 13.5; width50 3.2 vs 5.6). |
| SVEB | 27 | **10 Normal**, 2 VEB, 1 Fusion | Dominant remaining error: 10 subtle, low-energy SVEBs fall back to Normal. Correct SVEB energy 16.5, above50 17.1 vs error energy 7.5, above50 6.2. |
| VEB | 36 | 2 Normal, 2 SVEB | Wide/high-energy VEB mostly caught; the 4 errors have energy 22.8, above50 40.3 (still high), so they are boundary/hybrid beats. |
| Fusion | 32 | **6 VEB**, 1 Normal, 1 SVEB | 6 higher-energy/later-peak Fusions called VEB. Correct Fusion energy 7.5, argmax 0.53, late-peak 0.81 vs error energy 19.9, argmax 46.6, late-peak 0.37. |

### 3.3 Retrieval agreement and LLM overrides

v4 agreements: **152/160** with kNN11 (95.0%). Accuracy when same = **0.829** (126/152); when different = 0.500 (4/8).

| Override outcome | Count | Cases |
|---|---:|---|
| LLM right, kNN wrong | 4 | `case_0032` (true VEB; kNN Normal -> LLM VEB via early+later VEB exemplar); `case_0062`, `case_0107` (true Fusion; kNN Normal -> LLM Fusion via Fusion exemplar); `case_0124` (true SVEB; kNN Normal -> LLM SVEB via high-energy SVEB profile) |
| LLM wrong, kNN right | 2 | `case_0057` (true VEB; kNN VEB -> LLM Normal via wide BBB exemplar); `case_0087` (true SVEB; kNN SVEB -> LLM Fusion via Fusion exemplar) |
| Both wrong | 2 | `case_0038` (Fusion -> Normal; kNN VEB), `case_0088` (VEB -> SVEB; kNN Normal) |

Net LLM value over retrieval: **+2 correct cases** (130 vs 128). The exemplar rules help in some boundary cases but can also override a correct retrieval vote. The model's reasons mention retrieval on 130/160 outputs and 24/30 errors, confirming it relies on the cue.

### 3.4 Confidence

| Metric | v3 | v4 |
|---|---:|---:|
| Mean confidence correct | 0.720 | **0.810** |
| Mean confidence wrong | 0.603 | **0.676** |
| Wrong with confidence >=0.80 | 4 | **7** |
| Wrong with confidence >=0.90 | 1 | **3** |
| Accuracy when confidence >0.75 | 0.907 | **0.898** (n=108; 97 correct) |

v4 confidence bins: <=0.55 accuracy 50.0% (n=16); 0.55-0.65 75.0% (n=16); 0.65-0.75 65.0% (n=20); 0.75-0.85 87.3% (n=55); >0.85 92.5% (n=53). Confidence is higher and broadly monotonic, but wrong answers with high confidence increased because the model follows retrieval confidently even when retrieval is wrong.

### 3.5 Token/time cost

| Metric | v1 | v2 | v3 | v4 |
|---|---:|---:|---:|---:|
| Input tokens | 161,661 (incl. repair) | 144,348 | 181,152 | **209,326** |
| Output tokens | 6,140 | 5,976 | 6,178 | **6,261** |
| Reasoning tokens | 430,744 | 253,398 | 388,871 | **52,558** |
| Total tokens | ~598.5k | ~403.7k | ~576.2k | **~268.1k** |
| Sum of LLM call times | ~2,654 s | ~1,426 s | ~2,270 s | **~359 s** |
| Missing cases | 1 (repaired) | 0 | 0 | **0** |
| Reported cost | 0.0 | 0.0 | 0.0 | **0.0** |

v4 is much faster and uses fewer total tokens than v3 because retrieval voting collapses the reasoning burden (52.6k vs 388.9k reasoning tokens), even though the prompt is longer (30k vs 24k chars). All 20 batches returned 8/8 cases.

---

## 4. Error sources in v4

1. **SVEB -> Normal (10 of 30 errors, 33%):** low-energy subtle SVEBs (error mean energy 7.5, above50 6.2 vs correct SVEB 16.5/17.1). Retrieval under-calls SVEB because the pool has only 2,223 SVEB vs 4,000 Normal, and the low-energy SVEB morphology overlaps Normal. The kNN baseline makes the same 11 SVEB -> Normal errors; v4 inherits them. This is the main gap to the CNN.
2. **Fusion -> VEB (6 of 30 errors, 20%):** higher-energy, later-peak Fusions (error mean energy 19.9, above50 26.6, argmax 46.6, late-peak 0.37) are called VEB. The retrieval index has only **641 Fusion** beats (vs 4,000 VEB), and 7/10 kNN Fusion errors go to VEB. v4's new later-dominant Fusion exemplar helped precision (Fusion precision 0.970) but did not fix these high-energy Fusions because retrieval and VEB exemplars dominate. This is a class-imbalance artifact of nearest-neighbor retrieval.
3. **Normal and VEB are largely resolved:** Normal 35/40, VEB 36/40. The remaining errors are boundary cases (4 multi-peaked Normal -> SVEB; 2 VEB -> Normal via the wide BBB exemplar; 2 VEB -> SVEB).
4. **LLM value-add is modest and local:** v4's exemplars and ontology repair 4 kNN errors (mostly VEB/Fusion beats that kNN missed) but introduce 2 regressions; net +2 cases. The model role is mostly retrieval-verbalization plus a small morphology override.
5. **Why v4 still trails CNN by 7.5 points:** the 10 scalar features + 25-point profile cannot capture full 187-sample morphology; retrieval can only retrieve from that same lossy space. SVEB/Normal and high-energy Fusion/VEB boundaries require finer morphology and rhythm context.

---

## 5. Verdict and scientific limitations

**Verdict:** v4 is the strongest variant so far: **81.25% accuracy / 0.8122 macro-F1**, a large, statistically significant jump over v3, and within 7.5 accuracy points / 0.076 macro-F1 of the CNN ensemble. However, the gain is predominantly from **training retrieval**, not from improved LLM reasoning: retrieval-only kNN11 already gets 80.0% / 0.8008, and the LLM changes the outcome on only 8 cases (net +2). The best description is **retrieval-augmented LLM classification**, not pure text-only LLM classification.

Limitations:
- **Not pure prompt-only:** retrieval uses training labels and standardized feature distances. It is legitimate training data, no test labels, but it is a supervised retrieval component.
- **Benchmark-informed prompt iteration:** v4 (like v3) was designed after inspecting errors on the same 160 pilot beats; the 160 beats are no longer an untouched holdout. An independent test set is required for an unbiased estimate.
- **Retrieval pool imbalance:** 4,000 Normal / 4,000 VEB vs 2,223 SVEB / 641 Fusion matches natural/training sampling; distance-weighted votes still under-call SVEB and Fusion. Class-balanced retrieval or per-class neighbor distances are the obvious next lever.
- **Small n / single run:** 160 beats, 40/class; 95% Wilson interval around 81.25% is roughly +/-6 percentage points; one generation per batch. Paired comparisons (v3 -> v4 p < 0.001) are more informative than absolute CIs.
- **Prior information:** the prompt still states the benchmark is 40/class, which is true here but not deployable.
- **No RR/rhythm context:** prematurity remains unobservable from a single beat; the label ontology is approximated from morphology and retrieval.
- **Label ambiguity:** AAMI mapping of MIT-BIH annotations, not independent clinical adjudication.

**If continuing (v5 options):** class-balanced or per-class retrieval (equal neighbors per class) to fix SVEB/Fusion under-calling; retrieval based on profile/segment features or cosine similarity; adding training-pool high-energy Fusion and low-energy SVEB prototypes; and evaluating on a held-out subset not used for prompt design.

---

## 6. Files

- `PROMPT_V4_REPORT.md` - this report
- `results_v4\report.md`, `evaluation.json`, `evaluation_merged.csv` - v4 metrics, retrieval agreement, per-case table
- `results_v4\v1_v2_v3_v4_vs_cnn.png` - comparison figure
- `results_v4\error_analysis_enriched.csv` - per-case features, v3/v4/kNN predictions, correctness
- `results_v4\retrieval_hints.csv` - nearest3, kNN votes, kNN prediction, margins per case
- `results_v4\raw\`, `results_v4\batches\` - all v4 prompts, responses, events and per-batch outputs
- `results_v4\fewshot_examples.json` - 12 v4 training exemplars
- Scripts: `ecg_case_features_v4.py`, `make_pilot_v4.py`, `run_llm_pilot_v4.py`, `evaluate_llm_v4.py`, `analyze_errors_v4.py`
