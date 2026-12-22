# Prompt v5/v6 (Dual-Retrieval) — Results, Error Analysis, and Scientific Caveats

**Date:** 2026-12-22  
**Model:** `opencode-go/deepseek-v4.1-flash` only (installed OpenCode CLI; no other model, no Anthropic API).  
**Benchmark:** the same 160 blind, class-balanced official-test beats as v1-v4 (40 per class; identical case IDs and hidden labels).  
**Preservation:** v1=`results\`, v2=`results_v2\`, v3=`results_v3\`, v4=`results_v4\`, v5=`results_v5\`, v6=`results_v6\`; earlier outputs untouched.

---

## 0. Where are the prompts?

- **v4 prompt:** `D:\HeartBeat_project\llm_solution\results_v4\raw\prompt_batch_00.txt` ... `prompt_batch_19.txt`  
  Builder: `build_prompt_v4()` in `run_llm_pilot_v4.py`.
- **v5 prompt:** `D:\HeartBeat_project\llm_solution\results_v5\raw\prompt_batch_00.txt` ... `prompt_batch_19.txt`  
  Builder: `build_prompt_v5()` in `run_llm_pilot_v5.py`.
- **v6 prompt:** `D:\HeartBeat_project\llm_solution\results_v6\raw\prompt_batch_00.txt` ... `prompt_batch_19.txt`  
  Builder: `build_prompt_v6()` in `run_llm_pilot_v6.py` (same prompt as v5 except the strict waveform-authoritative decision rule).
- Earlier prompts: `results\raw\`, `results_v2\raw\`, `results_v3\raw\` (same file naming).

---

## 1. Headline results

| Version | Accuracy | Balanced accuracy | Macro-F1 | Predicted N/S/V/F | Missing |
|---|---:|---:|---:|---|---:|
| v1 original | 0.4875 | 0.4875 | 0.4998 | 58 / 37 / 37 / 28 | 1 (repaired) |
| v2 first revision | 0.6000 | 0.6000 | 0.5958 | 38 / 35 / 39 / 48 | 0 |
| v3 text-only, scientific audit | 0.6375 | 0.6375 | 0.6323 | 42 / 31 / 45 / 42 | 0 |
| v4 summary-feature retrieval | 0.8125 | 0.8125 | 0.8122 | 48 / 34 / 45 / 33 | 0 |
| Retrieval-only summary kNN11 | 0.8000 | 0.8000 | 0.8008 | 51 / 33 / 46 / 30 | - |
| **v5 dual retrieval (LLM discretion)** | **0.8812** | **0.8813** | **0.8813** | 46 / 32 / 49 / 33 | 0 |
| **v6 dual retrieval (waveform-authoritative rule)** | **0.9062** | **0.9062** | **0.9066** | 42 / 35 / 50 / 33 | 0 |
| Retrieval-only waveform kNN11 (raw187 cosine) | 0.9000 | 0.9000 | 0.9003 | 41 / 36 / 50 / 33 | - |
| CNN ensemble (same 160 beats) | 0.8875 | 0.8875 | 0.8877 | - | - |

**v6 is the strongest variant so far on this 160-beat balanced pilot: 90.62% accuracy / 0.9066 macro-F1.** It edges the raw-waveform kNN11 retrieval baseline (90.00% / 0.9003) by +1 case and the CNN ensemble (88.75% / 0.8877) by +1.875 accuracy points / +0.0189 macro-F1 on the same beats.

**Critical interpretation:** v6 is not evidence that the LLM can read ECGs. It follows a deterministic evidence rule using training-only retrieval: it matches the deterministic rule on **160/160** cases and agrees with raw-waveform kNN11 on **159/160** (the only difference is `case_0108`, the correct rescue by an independent summary channel). The jump from v3 (63.75%, text-only) to v6 (90.62%) comes from **retrieval over the raw waveform**, not from LLM morphology reasoning. Section 5 explains the dataset-redundancy caveat.

---

## 2. What changed in v5

v4 used one retrieval channel: 10 standardized scalar features, 11-NN Euclidean distance (summary kNN11, 80.0% baseline). v5 added a second, stronger channel while keeping all v4 exemplars and ontology fixes:

- `waveform_retrieval`: 11-NN by **cosine distance on the raw normalized 187-sample waveform** (training pool only). nearest3 + distance-weighted votes. Baseline: **90.00% accuracy / 0.9003 macro-F1** on the 160 beats.
- `summary_retrieval`: the v4 10-feature standardized Euclidean 11-NN (80.00% / 0.8008).
- Prompt v5 told the model: waveform is primary, summary is an independent second opinion; follow waveform unless weak, etc., but still allowed LLM discretion and morphology/exemplar overrides.
- Same 12 training exemplars, reference ranges, mean profiles, precise feature definitions and AAMI ontology as v4.
- Prompt length 31.6-31.8k chars per 8-case batch; all 160/160 predictions returned, cost 0.

### v5 result: LLM discretion hurt the retrieval baseline

v5 scored **88.12% / 0.8813**, below raw-waveform kNN11 (90.00% / 0.9003). It agreed with waveform retrieval on 155/160 cases (accuracy 0.903 on those) and overrode it on 5 cases (accuracy 1/5 right):

| Case | True | v5 | Wave kNN | Wave max / margin | Summary kNN | Summary max | Outcome |
|---|---|---|---:|---|---:|---:|---|
| `case_0108` | Normal | Normal | SVEB | 0.540 / 0.081 | Normal | 0.923 | **Correct override** (weak waveform + near-unanimous summary) |
| `case_0020` | SVEB | Normal | SVEB | 0.499 / 0.054 | Normal | 0.893 | Wrong override |
| `case_0081` | SVEB | Normal | SVEB | 0.575 / 0.150 | Normal | 0.703 | Wrong override |
| `case_0088` | VEB | Normal | VEB | 0.529 / 0.147 | Normal | 0.457 | Wrong override |
| `case_0159` | SVEB | Normal | SVEB | 0.391 / 0.069 | Normal | 0.661 | Wrong override |

The lesson: allowing the LLM to override waveform retrieval on weak/ambiguous votes mostly introduced errors (4 wrong, 1 right). v4's previous 81.25% had already shown the LLM can fix a few summary retrieval errors; with stronger raw retrieval, the LLM's judgment is no longer additive.

---

## 3. What changed in v6

v6 keeps the identical cases, retrieval hints, exemplars and ontology as v5; only the decision rule changed to a **deterministic evidence rule**:

1. Let `wave_top` = highest-vote class in `waveform_retrieval`; `wave_max` = its vote; `wave_margin` = top minus second.
2. Let `sum_top` / `sum_max` = same for `summary_retrieval`.
3. Default prediction = `wave_top`.
4. **Only exception (summary rescue):** if `wave_max < 0.60` AND `wave_margin < 0.25` AND `sum_max >= 0.90`, predict `sum_top`.
5. No morphology/exemplar override allowed; exemplars are supporting context only.
6. Output JSON schema unchanged; confidence 0.9+ only if channels agree or wave_max >=0.80.

The rule triggers on 3 cases: `case_0058` (wave Normal 0.433, summary Normal 0.918 -> same), `case_0097` (wave VEB 0.390, summary VEB 1.000 -> same, but true Fusion, so still wrong), `case_0108` (wave SVEB 0.540, summary Normal 0.923 -> changes to Normal, correct). Thus v6 = raw kNN11 + 1 corrected case = 145/160 = 90.625%.

### v6 per-class performance

| Class | v6 precision | v6 recall | **v6 F1** | wave kNN F1 | v5 F1 | CNN F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.905 | 0.950 | **0.927** | 0.914 | 0.884 | 0.860 |
| 1 SVEB | 0.971 | 0.850 | **0.907** | 0.895 | 0.861 | 0.873 |
| 2 VEB | 0.800 | 1.000 | **0.889** | 0.889 | 0.876 | 0.929 |
| 3 Fusion | 1.000 | 0.825 | **0.904** | 0.904 | 0.904 | 0.889 |

v6 beats the CNN on Normal, SVEB and Fusion F1; the CNN is still better on VEB F1 (0.929 vs 0.889) and has higher VEB precision. v6 predicts 50 VEB (40 true + 7 true Fusion + 2 true SVEB? Actually VEB column 50 = true VEB 40 + true SVEB 2 + true Fusion 7 + true Normal 1).

### v6 confusion matrix (rows true 0..3, cols pred 0..3)

```text
[[38,  1,  1,  0],
 [ 4, 34,  2,  0],
 [ 0,  0, 40,  0],
 [ 0,  0,  7, 33]]
```

15 errors total:

- **Fusion -> VEB: 7/15 errors.** All seven missed Fusions (`case_0015`, `0019`, `0038`, `0054`, `0085`, `0086`, `0097`) have waveform retrieval strongly or weakly favoring VEB, and summary often agrees (VEB summary max 0.73-1.00). Their feature means (energy 22.4, above50 30.0, width 8.1, argmax 53.1) are nearly identical to true VEB (energy 21.7, above50 31.0, width 21.3, argmax 53.0). The retrieval space cannot separate these labels; this is an irreducible error for this feature/waveform retrieval model (and a plausible label-ambiguity/noise region).
- **SVEB -> Normal: 4/15 errors** (`case_0053`, `0064`, `0126`, `0158`). Waveform retrieval confidently predicts Normal (0.75-1.00). `0064`, `0126`, `0158` have summary SVEB/VEB or split votes, but waveform is strong, so the rule does not rescue. `0126` is especially interesting: wave Normal 0.84, summary SVEB only 0.36 (split), v4 had predicted SVEB correctly via morphology.
- **SVEB -> VEB: 2/15 errors** (`case_0028`, `0070`). Waveform strong VEB (0.92 / 1.00); in `0070` summary agrees Normal 1.00 but rule cannot rescue because waveform is strong. Boundary/outlier beats.
- **Normal -> SVEB: 1** (`case_0101`); **Normal -> VEB: 1** (`case_0131`).
- **VEB: 40/40 correct** (highest class).

### v5 -> v6 transitions

v6 fixed 4 v5 errors (`case_0020`, `0081`, `0088`, `0159` — all were wrong summary overrides) and broke **0** v5 correct cases. Net +4 correct (141 -> 145/160).

### Confidence v6

- Mean confidence correct 0.912, wrong 0.813; wrong answers with confidence >=0.80: 11; >=0.90: 7.
- Confidence >0.75 accuracy: 0.920; top bin >0.85 accuracy 0.939 (n=131).
- The model is still overconfident on wrong answers; self-reported confidence should not be used as a clinical abstention signal.

---

## 4. Token / time cost

| Metric | v1 | v2 | v3 | v4 | v5 | v6 |
|---|---:|---:|---:|---:|---:|---:|
| Input tokens | 161,661 (incl. repair) | 144,348 | 181,152 | 209,326 | 205,773 | **229,085** |
| Output tokens | 6,140 | 5,976 | 6,178 | 6,261 | 5,969 | **5,997** |
| Reasoning tokens | 430,744 | 253,398 | 388,871 | 52,558 | 15,990 | **7,866** |
| Total tokens | ~598.5k | ~403.7k | ~576.2k | ~268.1k | ~227.7k | **~242.9k** |
| Sum of LLM call times | ~2,654 s | ~1,426 s | ~2,270 s | ~359 s | ~144.7 s | **~85.9 s** |
| Missing cases | 1 (repaired) | 0 | 0 | 0 | 0 | **0** |
| Reported cost | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | **0.0** |

v6 is fast because the deterministic evidence rule leaves very little for the model to reason about (7.9k reasoning tokens across 20 batches). All 20 batches returned 8/8 cases.

---

## 5. Scientific caveats (important)

1. **v6 is a retrieval system wrapped by an LLM, not LLM ECG reasoning.** It matches a deterministic rule on 160/160 cases; 159/160 outputs equal raw-waveform kNN11, and the single change is a rule-based summary rescue. The raw-waveform kNN11 baseline alone reaches 90.0% / 0.9003, already ahead of the CNN on this pilot.
2. **Train/test near-duplicate redundancy.** Raw-waveform cosine retrieval finds training beats at cosine distances of 0.00-0.02 for many test beats (the exact same 187-point shape), and raw cosine kNN11 reaches 90% without any training. The MIT-BIH beats in the official train/test CSVs come from the same records/patients, so nearest-neighbor retrieval can match near-identical beats across the split. This is also why the supervised CNN reaches 98.5% overall. The 90% pilot result does **not** demonstrate generalization to new patients or clinics.
3. **Benchmark-overfit thresholds.** The v6 rescue thresholds (`wave_max <0.60`, `wave_margin <0.25`, `sum_max >=0.90`) were chosen after inspecting v5 conflict cases on the same 160 beats. This is benchmark-informed rule fitting; the +1 case gain over raw kNN is small and should not be over-interpreted. An independent patient-held-out test is needed.
4. **Balanced prior still stated in prompt** (40/class). True for this benchmark, not for deployment.
5. **Only training labels were used in retrieval**; no test labels entered prompts or indices. Ground truth is the project's AAMI mapping of MIT-BIH annotations, not independent clinical adjudication.
6. **v5/v6 still treat single beats without RR/rhythm context**; prematurity remains unobservable.
7. **The best text-only LLM result remains v3 (63.75% / 0.6323).** For strict "pure LLM" research, v3 is the relevant endpoint; v4-v6 are retrieval-augmented systems.

---

## 6. Error-source summary across versions

- v1-v3 errors were dominated by LLM ontology/feature-summary misreading (low-energy Normal -> SVEB/VEB, wide AAMI-N -> VEB, template-driven Fusion overcalling).
- v4 errors were dominated by summary retrieval limitations (10 scalar features miss shape): SVEB -> Normal 10, Fusion -> VEB 6.
- v5 added raw-waveform retrieval, which fixed most of those (SVEB F1 0.861, Normal 0.884, Fusion 0.904) but LLM discretion overrode correct retrieval on 4 weak-vote cases, dropping below the raw retrieval baseline.
- v6 removed harmful discretion; residual 15 errors are 7 Fusion -> VEB (feature-identical to VEB), 4 SVEB -> Normal, 2 SVEB -> VEB, 1 Normal -> SVEB, 1 Normal -> VEB. Remaining gains would require richer waveform/rhythm context or patient-held-out validation, not more prompt wording.

---

## 7. Files

- `PROMPT_V5_V6_REPORT.md` - this report
- `results_v5\`: `report.md`, `evaluation.json`, `evaluation_merged.csv`, `error_analysis_enriched.csv`, `retrieval_hints.csv`, `pilot_cases.txt`, `raw\`, `batches\`
- `results_v6\`: `report.md`, `evaluation.json`, `evaluation_merged.csv`, `error_analysis_enriched.csv`, `retrieval_hints.csv`, `pilot_cases.txt`, `raw\`, `batches\`, `v1_to_v6_vs_baselines.png`
- `results_v5\v1_to_v5_vs_baselines.png` - v5 comparison figure
- Scripts: `ecg_case_features_v5.py`, `make_pilot_v5.py`, `run_llm_pilot_v5.py`, `evaluate_llm_v5.py`, `analyze_errors_v5.py`; `make_pilot_v6.py`, `run_llm_pilot_v6.py`, `evaluate_llm_v6.py`, `analyze_errors_v6.py`
- v4 prompt: `results_v4\raw\prompt_batch_00.txt` ... `prompt_batch_19.txt`
