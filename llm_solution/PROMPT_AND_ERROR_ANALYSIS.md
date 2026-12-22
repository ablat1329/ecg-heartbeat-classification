# Prompt Audit & Misclassification Pattern Analysis — LLM ECG Pilot

**Scope:** the 160-case blind pilot in `llm_solution/results/` (40 beats/class, 8 cases per LLM batch, model `opencode-go/deepseek-v4.1-flash`).  
**Inputs audited:** `results/raw/prompt_batch_00.txt`, `results/fewshot_examples.json`, `results/llm_predictions.csv`, `results/evaluation_merged.csv`, `results/error_analysis_enriched.csv`.  
**Reproduce:** `python analyze_errors.py`.

---

## 1. Headline

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| DeepSeek LLM | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |
| Majority baseline | 0.2500 | 0.2500 | 0.1000 |

LLM confusion matrix (rows = true Normal / SVEB / VEB / Fusion; columns = predicted):

```
            pred N  pred S  pred V  pred F
true N         19      10      10       1
true S         20      16       4       0
true V          8       8      20       4
true F         11       3       3      23
```

Predicted class totals: Normal 58, SVEB 37, VEB 37, Fusion 28 (true is 40 each).

---

## 2. Prompt bugs found

### Bug P1 — Contradictory class-prior wording vs balanced pilot sample
- Prompt said: Normal is the **"majority class"**; SVEB is **"rare"**; Fusion is **"very rare"**; and "SVEB is rare, so only choose 1 when evidence genuinely favors it over Normal."
- Reality: the pilot is **class-balanced 25% each** (40/40/40/40), and the prompt also gives **one few-shot example per class** (suggesting equal prior). The signals conflict.
- Effect: the LLM predicted **only 28 Fusion** (recall 0.575; 11/40 Fusions missed as Normal) and only **16/40 SVEB** correctly (recall 0.400), while still over-predicting SVEB overall (37 SVEB predictions with precision 0.432). Prior wording pulled decisions toward Normal for rare-looking cases and interfered with macro-F1 optimization.
- **Fix:** state the real evaluation prior (or remove prevalence words entirely when optimizing macro-F1); make text prior, few-shot counts and evaluation sample prior consistent.

### Bug P2 — Only one few-shot exemplar per class → prototype/template overfitting
Four examples (one per class) were randomly drawn; the LLM repeatedly matched cases to that single template (reason keyword "example"/"matches" — 17+ occurrences).
- The **Fusion exemplar** is a very specific morphology: peak at sample 1, width50=3, later peak at 59 (0.75), energy 8.26, area 18.55.
- Cases the LLM classified as Fusion correctly match that template: mean energy **7.97**, argmax **0.65**, later_peak **0.81**. Fusion cases it got **wrong** have higher energy **12.65**, argmax **22.1**, later_peak **0.60** — the model did not recognize non-template Fusions and sent them mainly to Normal (11/17 errors).
- The **SVEB exemplar** has high energy (15.07, 67th percentile) and high area (36.84), narrow spike width 3, with a sustained elevated mid profile. The LLM then treated "narrow + high energy/area/elevated plateau" as the SVEB signature: true SVEB errors include 20/24 reason strings saying "narrow" and 20/24 citing energy/area; it also mislabelled 10 true Normals and 8 true VEBs as SVEB.
- **Fix:** 4–8 diverse exemplars per class covering low/high energy, peak-at-boundary vs later peak, narrow/wide VEB, subtle SVEB, and different Fusion patterns; or per-case nearest-exemplar retrieval from the training set.

### Bug P3 — Misleading cues based on a lossy/buggy feature summary
- Prompt hint: "Wide QRS-like width and large/broad early deflection → VEB." But the `width_at_50%peak` feature is measured around the **global peak**; the peak sits at **sample 0** in 53% of Normal, 47% of SVEB, 38% of VEB and 60% of Fusion beats, where the width is truncated at the boundary. **35% of VEB beats have width50 ≤ 5 samples**.
- Result: the model only recognized VEB when it was extreme: correctly classified VEB had mean width50 **37.3** and energy **31.3**, while missed VEB had width50 **5.3** and energy **12.1**; 8 VEB→Normal, 8 VEB→SVEB. Error reasons for VEB include "narrow" in 15/20 cases.
- The **187→20-point condensed profile** plus summary stats loses P-wave/QRS micro-morphology and mid-beat structure. The `later_peak` feature takes the maximum after `argmax+8` and often captures noise/next wave, reinforcing the one Fusion template.
- **Fix:** compute robust QRS width on a peak-normalized/centered waveform (or multiple candidate peaks), use a higher-resolution profile (e.g., 40–60 points or multiscale segment stats), include amplitude/shape in clinical bands, and don't write rules the features cannot support.

### Bug P4 — No guidance for low-amplitude/normal variants and noise
- True Normal beats **misclassified** had mean energy **5.8**, width50 **2.5**, zero crossings **9.6**; **correctly** classified Normals had energy **20.5**, width50 **7.9**, zero crossings **4.7**.
- The LLM treated low-energy, narrow, noisy/multi-peaked Normal beats as abnormal: 10 Normal→SVEB, 10 Normal→VEB, 1 Normal→Fusion. Reason examples: "Narrow but complex multi-peaked … favors SVEB"; "Extremely wide bizarre complex with huge energy…" on a normal beat.
- **Fix:** add explicit normal-variant/artefact guidance and exemplars of noisy low-energy Normals; require a conservative threshold for calling ectopy on low-amplitude beats; include signal-quality/noise descriptors instead of raw zero-crossing count.

### Bug P5 — Free-text reasoning & confidence without calibration
- Prompt asked for a confidence number and a short reason but gave no calibration rubric.
- Correct answers mean confidence **0.796** (median 0.82) vs wrong **0.672** (median 0.65) — directionally useful but weak; **21 of 82 wrong answers had confidence ≥ 0.80, and 6 ≥ 0.90**.
- Accuracy by confidence bin: ≤0.55: **25.9%** (n=27); 0.55–0.65: **29.0%** (31); 0.65–0.75: **33.3%** (24); 0.75–0.85: **62.2%** (37); >0.85: **75.6%** (41). Even the most confident 78 cases reach only **69.2%** accuracy — far below the CNN.
- **Fix:** treat confidence as uncalibrated; calibrate on a validation split, define abstain/uncertain thresholds, and evaluate selective accuracy/coverage; don't rely on LLM self-reported confidence.

### Bug P6 — Batch formatting/JSON schema can drop cases
- With 8 cases + reasons per call, **batch 17 returned valid JSON with only 7 of 8 cases** (`case_0144` omitted); it required a manual repair call (`repair_missing_case.py`, 10.6 s, predicted class 2).
- Long reasoning (429k reasoning tokens across 20 batches!) plus multi-item output also makes response truncation/skip more likely.
- **Fix:** smaller batches (2–4 cases), explicit numbered checklist and exact expected count in schema, validate every expected `case_id` and retry missing ones automatically, or one case per call (higher harness overhead but reliable). Keep logs per batch (already implemented).

### Bug P7 — Potential batch cross-talk and non-determinism
- All 8 cases are in one generation; the model can compare within batch despite "classify independently", and its run-to-run reasoning is stochastic (reasoning tokens vary, batch 13 needed a retry). Single-case calls or randomized batch orders + repeated runs would be needed to estimate variance; current pilot has one run per batch.

### What was done right
- Labels were withheld from cases; few-shot examples came strictly from the official training split; 160/160 predictions were obtained after repairing the omitted case; raw prompts/responses/events were archived for audit; no tools were called by the LLM; only the approved model was used.

---

## 3. Misclassification patterns by true class

| True class | Correct/40 | Main error flow | Feature signature of errors vs correct | Reason clues |
|---|---:|---|---|---|
| **0 Normal** | 19 | 10→SVEB, 10→VEB, 1→Fusion | Errors: **low energy 5.8, narrow width 2.5, high zero-crossings 9.6**; correct: energy 20.5, width 7.9, zc 4.7 | 14/21 errors mention elevated/plateau, 13 broad/wide, 13 energy/area; over-reading mild irregularities as ectopy |
| **1 SVEB** | 16 | **20→Normal**, 4→VEB | Correct: high energy 17.0, area 39.5, width 2.8; errors: lower energy 11.3, width 9.2 | "narrow" in 20/24 errors, energy/area in 20/24; low-energy SVEBs fall back to Normal due overlap + "rare" prior |
| **2 VEB** | 20 | 8→Normal, 8→SVEB, 4→Fusion | Correct: **energy 31.3, width50 37.3**; errors: energy 12.1, width50 5.3 | "narrow" in 15/20 errors; only extreme/broad VEBs are recognized; rubric width cue fails for narrow/truncated features |
| **3 Fusion** | 23 | **11→Normal**, 3→SVEB, 3→VEB | Correct: low energy 8.0, early peak argmax 0.7, later_peak 0.81; errors: energy 12.7, argmax 22.1, later_peak 0.60 | Template-matching to the single Fusion example; non-template Fusions look Normal; "very rare" prior suppresses recall. Precision is high (0.821) but recall 0.575 |

**Overall pattern:** the LLM's errors are not random; it behaves like a **rule/template matcher on summary statistics**:
- It detects *extreme VEB* (huge width/energy) and *Fusion beats resembling the one example*, but fails on moderate/narrow VEB and all subtle SVEB.
- It over-treats **low-energy noisy Normal beats** as SVEB/VEB and uses "narrow + energy/area" as a proxy for SVEB.
- Error reason keywords: *narrow* (86 overall), *qrs* (81), *energy* (59), *broad* (37), *elevated* (35) — the model leans on a handful of features rather than true waveform morphology.

---

## 4. Why the prompt cannot be patched into competitiveness

Even after fixing priors, few-shot diversity and features, the text LLM never sees the actual 187-sample waveform; SVEB vs Normal differences are tiny and spatial-shift dependent. A CNN has learned convolutional templates + shift invariance and gets F1 0.87–0.93 on the same balanced beats. Realistic improvements would be:
1. **Multimodal/VLM** input of the actual plotted waveform (not available in the approved text model here).
2. **Hybrid architecture:** CNN probabilities + SHAP/features → LLM only for explanation/routing uncertain beats.
3. If pure prompt is required: feature-v2 + 4–8 diverse exemplars/class + no misleading priors + small batches + calibrated abstention — still expect a large gap to the CNN.

---

## 5. Suggested revised prompt spec (if re-tested)

```
Role: ECG beat classifier over 4 AAMI classes.
Prior: the evaluation sample is class-balanced (25% each). Do not use natural-prevalence guesses.
Inputs: features_v2 (higher-resolution profile + robust QRS width + P/T band stats).
Examples: 4 diverse labeled exemplars per class from training (cover low/high energy, early/late peak, noisy Normal, wide/narrow VEB, subtle SVEB, multiple Fusion morphologies).
Rules:
- Normal includes low-amplitude/noisy variants; do not call ectopy on minor fluctuations alone.
- SVEB overlaps Normal; focus on subtle early/mid morphology, not raw energy alone.
- VEB may present with a narrow global peak in this segmentation; do not rely only on width_at_50%.
- Fusion is not only "two peaks"; consider mixed morphology broadly.
Output schema: {"predictions":[{"case_id":..., "predicted_class":0-3, "alternate_class":0-3, "confidence":0.0, "reason":"<=12 words"}]}
Validate: exact case_id set; retry missing cases; batch size 4; temperature 0; log raw responses.
```
