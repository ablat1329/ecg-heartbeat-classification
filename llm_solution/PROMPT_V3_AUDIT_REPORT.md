# Prompt v3 — Scientific Audit, Error-Source Analysis, and Rerun Report

**Date:** 2026-12-22  
**Model:** `opencode-go/deepseek-v4.1-flash` only (installed OpenCode CLI; no other model, no Anthropic API).  
**Benchmark:** the same 160 blind, class-balanced official-test beats used in v1 and v2 (40 per class; same case IDs and hidden labels).  
**Preservation:** original run stays in `results\`; first revision stays in `results_v2\`; all v3 outputs are new files in `results_v3\`. No previous outputs were overwritten.

---

## 1. Executive summary

| Prompt version | Accuracy | Balanced accuracy | Macro-F1 | Predicted distribution (N/S/V/F) | Missing cases |
|---|---:|---:|---:|---|---:|
| v1 original | 0.4875 | 0.4875 | 0.4998 | 58 / 37 / 37 / 28 | 1 (repaired) |
| v2 first revision | 0.6000 | 0.6000 | 0.5958 | 38 / 35 / 39 / 48 | 0 |
| **v3 scientific-audit revision** | **0.6375** | **0.6375** | **0.6323** | **42 / 31 / 45 / 42** | **0** |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 | - | - |

v3 reached **63.75% accuracy / 0.6323 macro-F1**, up from v2's 60.00% / 0.5958 (+3.75 accuracy points, +3.65 macro-F1 points) and from v1's 48.75% / 0.4998 (+15.0 accuracy points, +13.25 macro-F1 points). On paired cases, v2 -> v3 fixed 14 errors and broke 8 (exact McNemar p = 0.286, not statistically significant at n=160); v1 -> v3 fixed 28 and broke 4 (p < 0.001). Gains came from **VEB** (F1 0.658 -> 0.729), **Normal** (0.487 -> 0.537, including 2/5 wide AAMI-N beats now recognized vs 0/5), **Fusion precision** (0.646 -> 0.738; false positives 17 -> 11), and **confidence calibration** (wrong answers with confidence >=0.80: 13 -> 4; accuracy at confidence >0.75: 0.708 -> 0.907). **SVEB regressed** (F1 0.533 -> 0.507, recall 0.50 -> 0.45) and is now the weakest class: Normal <-> SVEB confusion alone accounts for 23 of 58 v3 errors (40%). v3 is still **25 accuracy points and 0.255 macro-F1 below the CNN ensemble**; prompt revision has diminishing returns.

---

## 2. Scientific audit of the v2 prompt

### 2.1 Label ontology: v2 misdefined AAMI class 0

The project labels use the standard AAMI EC57 beat groups, as used by MIT-BIH/AAMI benchmarks:

- **AAMI N:** normal sinus beats **plus bundle-branch-block (LBBB/RBBB) beats and atrial/junctional escape beats**
- **AAMI S:** atrial premature, aberrated atrial premature, junctional premature, supraventricular premature
- **AAMI V:** premature ventricular contractions and ventricular escape
- **AAMI F:** fusion of a ventricular and a normal beat
- **AAMI Q:** paced/unknown/unclassifiable (excluded from this 4-class task)

v2 wrote:

> "0 = Normal beat. Usual narrow QRS and P/QRS/T morphology. NORMAL INCLUDES low-amplitude, mildly noisy, multi-peaked Normal variants..."

and in the decision rules:

> "Prefer VEB for clearly broad/high-energy abnormal complexes..."

That is scientifically wrong for AAMI N. It omits wide-complex bundle-branch-block beats, and the "broad/high-energy -> VEB" rule directly conflicts with AAMI N membership. Among the 40 true class-0 pilot beats, **5 had >=30 samples above 50% of peak; all 5 were predicted VEB (0/5 correct)**. Examples: `case_0078` (131 samples >=50% peak, width50=78, energy=60.5) and `case_0083` (126 samples, energy=57.1) were called VEB with confidence 0.85-0.95. The v2 prompt therefore encoded a label-ontology error, not merely an imperfect hint.

### 2.2 Feature names did not match the mathematics

v2 described several lossy summary statistics as if they were clinical measurements:

| v2 prompt wording | Actual computation | Scientific problem |
|---|---|---|
| `zero_crossings` | `sum(diff(sign(x - 0.1)) != 0)` | Counts crossings of level **0.1**, not zero crossings. The normalized waveform is in [0,1]; true zero crossings are almost absent. |
| `area` | `sum(x)` over 187 normalized samples | An amplitude sum (arbitrary units), not a clinical voltage-time integral/area. |
| `energy` | `sum(x^2)` | Sum of squared normalized amplitudes, not physical energy; depends on windowing and normalization. |
| `later_peak` | `max(x[argmax+8:])` | A maximum after the global peak, **not necessarily a peak** and not a second QRS; can be a T wave or baseline remnant. |
| `qrs_shape` / `width_at_50%peak` | Contiguous samples >=50% of global max around the global peak | Not a QRS duration; truncated when the global peak is at sample 0/186, and may span non-QRS waves. |
| "cut near the R-peak (dominant QRS often in samples 0-20)" | Observed `argmax`: 0 in 38-60% of beats; <=20 in 50-90% | Misleading for the 35-50% of beats whose dominant peak is later; v2 also used "qrs_shape" for all of them. |
| `peaks` | Top 4 local maxima, prominence >=0.08, distance >=4 | Only the 4 tallest peaks, not all peaks; no clinical P/QRS/T assignment. |

This matters because the model's reasons explicitly cite these names. In v2 errors, "energy/area" appears in 41/64 error reasons (20/20 SVEB errors); "low zero-cross" and "narrow" are used as diagnostic rules. The prompt was asking the model to reason clinically from quantities that are not clinical measurements.

### 2.3 The exemplars were not as diverse as the prompt claimed

v2 included 2 exemplars per class, but:

- **Fusion:** both exemplars have the same template - global peak at sample 0 plus a distinct later peak at sample 64/59, `later_peak` 0.90/0.78, energy 7.34/9.67, area 18.77/22.63. The second is only modestly higher-energy, not a different peak-timing pattern. Both have `argmax = 0`. The prompt claimed "some are higher-energy mid-beat mixtures, some subtle", but no exemplar showed a later global peak or a wide/high-energy mixture.
- **Normal:** both exemplars are narrow (width50 2 and 8; above50 5 and 8). No wide AAMI-N/BBB example was provided.
- **SVEB:** both exemplars are narrow (width50 5 and 2) with energies 9.3 and 21.0. No wide/aberrated SVEB example was provided, even though aberrated atrial premature beats belong to AAMI S and can resemble VEB.

Exemplar anchoring is visible in the outputs: the word "exemplar" appears in 31/160 v2 reasons (9/64 errors), e.g. "resembles Normal exemplar", "resembles SVEB exemplar", "matches fusion". With only 2 examples per class, this becomes prototype matching rather than morphology reasoning.

### 2.4 Direct contradiction on Fusion vs two-peak beats

v2 said "Fusion is heterogeneous - not only early peak + later peak", but the two Fusion exemplars both displayed exactly early peak + later peak, and the feature `later_peak` was highlighted in the reference ranges. The result was Fusion over-calling: **predicted 48 Fusion vs 40 true**; 17 false positives (6 Normal, 7 SVEB, 4 VEB) vs 9 false negatives (43% precision loss). In 17 Fusion false positives, the reasons mention "early" in 16, "distinct" in 8, "later peak" in 7, "mixed" in 6. True Fusion and false-positive Fusion have nearly identical summary features (energy 7.75 vs 7.97; amplitude_sum 17.95 vs 18.64; above50 8.81 vs 6.94), so the model was keying on "early sharp + later wave" instead of a genuine AAMI-F hybrid pattern.

### 2.5 Reference ranges: useful context, but another prototype anchor

v2 added per-class training-set 25/50/75th percentile ranges. This is legitimate training-only context, but the class-conditional ranges for a lossy feature set can act as a nearest-centroid classifier. The Fusion row (`later_peak=0.77/0.84/0.89`, `argmax=0/0/1`) reinforces the same template as the two Fusion exemplars. Reference ranges were kept in v3 but relabeled with the exact mathematical feature names and an explicit warning that classes overlap strongly and ranges are not diagnostic cutoffs.

### 2.6 Clinical omission: prematurity is unobservable in a single beat

AAMI S and V are defined partly by **prematurity relative to the underlying rhythm**. The prompt gives one isolated beat and no RR interval, previous/next beat, or rhythm context. The model cannot determine whether a beat is premature; it can only use morphology. This is an irreducible information limit of the single-beat pure-LLM setup, not something prompt wording can fully repair. v3 states the AAMI groups explicitly but still cannot supply missing rhythm context; this remains a core reason the text LLM cannot match a model that has learned dataset-specific waveform morphology.

### 2.7 Methodological caveats in the v2 experiment

- **Prior information:** v2 tells the model "exactly 40 cases per class (25% each)". This is true for the stratified benchmark but is test-composition/prior information that would not be available in real deployment. The gain from v1 to v2 partly reflects fixing a prior mismatch, not only better morphology reasoning.
- **Confounded revisions:** v1 -> v2 changed prior wording, rubric, exemplars, reference ranges, feature definitions, and fixed a `later_peak` out-of-bounds bug. v2 -> v3 similarly changes ontology, feature labels, exemplars, reference presentation, and mean profiles. These are package revisions, not single-factor causal ablations.
- **Small n and single run:** 160 beats (40/class) gives a 95% Wilson interval of roughly +/-7.6 percentage points around 60%; each version was run once. The 29-point gap to the CNN is far larger than that uncertainty, but small per-class F1 differences should not be over-interpreted.
- **Label source:** ground truth is the project's AAMI mapping of MIT-BIH annotations, not independent clinical adjudication. Some single-beat labels are inherently ambiguous.

---

## 3. v2 misclassification patterns and error sources (evidence)

### 3.1 Confusion and per-class flows

v2 confusion matrix (rows = true 0..3 Normal/SVEB/VEB/Fusion, columns = predicted 0..3):

```text
[[19,  8,  7,  6],
 [ 9, 20,  4,  7],
 [ 4,  6, 26,  4],
 [ 6,  1,  2, 31]]
```

| True class | Correct | Error flows | Correct-class means | Error-class means | Interpretation |
|---|---:|---|---|---|---|
| Normal | 19/40 | 8 SVEB, 7 VEB, 6 Fusion | energy 19.9, width50 7.5, threshold-crossings 4.8 | energy 6.5, width50 2.9, crossings 9.5 | Bimodal failure: low-energy noisy Normals over-called SVEB/Fusion; wide high-energy Normals called VEB |
| SVEB | 20/40 | 9 Normal, 7 Fusion, 4 VEB | energy 15.0, width50 3.1, mid share 0.48 | energy 12.1, width50 10.2, mid share 0.34 | 15/20 errors are low-energy (<10) subtle SVEB; 4/20 are wide/high-energy SVEB called VEB |
| VEB | 26/40 | 6 SVEB, 4 Normal, 4 Fusion | energy 27.3, width50 29.6, above50 42.7 | energy 11.3, width50 5.9, above50 9.4 | Only extreme broad/high-energy VEBs are reliably recognized; moderate/narrow-peak VEBs fall to SVEB/Normal |
| Fusion | 31/40 | 6 Normal, 2 VEB, 1 SVEB | energy 7.8, argmax 0.5, later_peak 0.83, mid 0.49 | energy 17.6, argmax 41.7, later_peak 0.33, mid 0.33 | Non-template (later-peak, higher-energy) Fusions missed; early-peak+late-wave beats over-called as Fusion |

### 3.2 Normal errors are bimodal

- 6/21 Normal errors have energy <10: 5 called Fusion, 1 SVEB. They are low-amplitude/multi-peak beats misread as abnormal.
- 8/21 have energy >=20: 6 called VEB, 2 SVEB.
- **5/5 Normal beats with >=30 samples above 50% of peak were called VEB** (see section 2.1), with high confidence (`case_0078` 0.95; `case_0157` 0.88; `case_0083` 0.85).

### 3.3 Fusion over-call is template-driven

- Precision 0.646, recall 0.775, F1 0.705; 48 predicted vs 40 true.
- 17 false positives: true SVEB 7, Normal 6, VEB 4.
- Exemplar keyword in reasons: "exemplar" in 31/160 outputs; "later peak" in 7/17 Fusion false positives; "distinct" in 8/17.
- Example: `case_0100` (true Normal, energy 7.9, argmax 0, late_peak 0.97) predicted Fusion with confidence 0.88: "Early sharp QRS plus distinct late peak, classic Fusion pattern." This is exactly the Fusion exemplar template, not an AAMI-F hybrid.

### 3.4 v1 -> v2 change is real but confounded

v2 fixed **24** v1 errors and broke **6** v1 correct answers (McNemar exact p = 0.0014). Fixes by true class: Fusion +9, VEB +8, SVEB +5, Normal +2. Most fixes were Fusion/from Normal (8), SVEB/from Normal (5), VEB/from SVEB (4). The net gain is statistically credible, but because the feature set, exemplars, priors, and prompt all changed, it is not a clean single-variable ablation.

### 3.5 Error complementarity with CNN

On the same 160 beats, the CNN ensemble was correct on **51/64** v2 LLM errors; v2 was correct on **5/18** CNN errors; both were wrong on 13 (oracle upper bound 147/160 = 91.9%). This supports a hybrid CNN-first/LLM-explanation or selective-review design rather than pure LLM classification.

---

## 4. What changed in v3

| v2 problem | v3 change |
|---|---|
| AAMI N wrongly described as narrow Normal only | v3 states AAMI N includes normal sinus, LBBB/RBBB, and atrial/junctional escape; explicitly warns wide/high-energy beats are not automatically VEB |
| VEB rule "prefer VEB for broad/high-energy abnormal complexes" contradicted AAMI N | v3 says class-0 BBB and VEB can both be wide/high-energy; compare against both wide class-0 and VEB exemplars; use full morphology |
| Feature names overstated clinical meaning | v3 uses exact names: `sum_of_squares_energy`, `amplitude_sum`, `samples_at_or_above_50%_of_peak`, `contiguous_width50_around_global_peak`, `max_sample_after_(global_peak_index+8)`, `sign_changes_across_0.1_threshold`, and labels segment bins and profile sampling explicitly |
| "cut near R-peak / QRS often 0-20" was inaccurate | v3 states the dominant peak may be near sample 0 or later; describes 25-point profile and boundary truncation accurately |
| No wide class-0 exemplar | v3 has **9 exemplars**: 3 Normal (typical narrow; wide/high-energy AAMI-N/BBB; low-energy noisy Normal), 2 SVEB (low/high energy), 2 VEB (wide; narrow global peak), 2 Fusion |
| Fusion exemplars both early-peak + later-peak | v3 keeps two Fusion patterns but adds an explicit warning not to call Fusion for any two-peak/later-wave beat; requires genuine hybrid ventricular+normal evidence |
| Reference ranges could anchor on misleading names | v3 keeps percentile ranges using precise names and adds per-class mean 25-point training profiles, explicitly labeled rough/overlapping, not templates |
| SVEB described mainly as high-energy risk | v3 states SVEB is heterogeneous low/high energy, includes aberrated APB/junctional types, and high energy alone is not diagnostic |
| Batch completeness failures in v1 | v3 adds explicit count check and per-batch validation; all 20 batches must contain 8/8 cases |

v3 prompt length is 24,333-24,427 characters per 8-case batch (under the 30k CLI limit). Raw prompts/responses/events are archived under `results_v3\raw\`.

## 5. v3 results and error analysis

### 5.1 Headline and per-class metrics

| Class | v3 precision | v3 recall | **v3 F1** | v2 F1 | v1 F1 | CNN F1 (same beats) |
|---|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.524 | 0.550 | **0.537** | 0.487 | 0.388 | 0.860 |
| 1 SVEB | 0.581 | 0.450 | **0.507** | 0.533 | 0.416 | 0.873 |
| 2 VEB | 0.689 | 0.775 | **0.729** | 0.658 | 0.519 | 0.929 |
| 3 Fusion | 0.738 | 0.775 | **0.756** | 0.705 | 0.676 | 0.889 |

Predicted class totals (true = 40 each): v3 Normal 42, SVEB 31, VEB 45, Fusion 42 (v2: 38/35/39/48; v1: 58/37/37/28). v3 is the best-balanced class distribution so far.

v3 confusion matrix (rows true 0..3, columns predicted 0..3):

```text
[[22, 12,  5,  1],
 [11, 18,  6,  5],
 [ 4,  0, 31,  5],
 [ 5,  1,  3, 31]]
```

| True class | v3 correct | v3 error flows | v2 correct | What changed |
|---|---:|---|---:|---|
| Normal | 22/40 | 12 SVEB, 5 VEB, 1 Fusion | 19/40 | Wide AAMI-N/BBB recognized: 2/5 with >=30 above-50% samples now correct vs 0/5 in v2 (`case_0078`, `case_0083` called Normal). Normal -> Fusion dropped 6 -> 1, but Normal -> SVEB rose 8 -> 12. |
| SVEB | 18/40 | 11 Normal, 6 VEB, 5 Fusion | 20/40 | Recall fell 0.50 -> 0.45; precision rose 0.571 -> 0.581. 17/22 SVEB errors have energy <10 (mostly subtle beats called Normal/Fusion); 5/22 are wide/high-energy SVEB called VEB. |
| VEB | 31/40 | 4 Normal, 0 SVEB, 5 Fusion | 26/40 | Recall 0.65 -> 0.775; VEB -> SVEB confusion disappeared (6 -> 0), but 5 low/moderate-energy VEBs became Fusion. Correct VEBs remain high-energy/wide: energy 24.9, width50 25.9, above50 37.7 vs errors energy 10.5, width 5.3, above50 8.1. |
| Fusion | 31/40 | 5 Normal, 1 SVEB, 3 VEB | 31/40 | Recall unchanged 0.775, but precision 0.646 -> 0.738 because false positives fell 17 -> 11 (5 SVEB, 5 VEB, 1 Normal). 9 Fusions missed: 5 to Normal (4 very low energy plus one extreme energy 85), 3 higher-energy to VEB, 1 to SVEB. |

### 5.2 Paired v2 -> v3 analysis

- **Fixed 14, broken 8** (exact McNemar p = 0.286): net +6 correct (96 -> 102/160). Fixes: Normal +5, VEB +6, SVEB +2, Fusion +1. Breaks: Normal 2, SVEB 4, VEB 1, Fusion 1. The modest overall gain is not statistically significant at n=160.
- Biggest improvement: VEB, especially VEB no longer being called SVEB, and fewer Normal -> VEB errors (7 -> 5), consistent with the AAMI-N/BBB correction. v3 also completely removed VEB -> SVEB errors.
- Biggest regression: SVEB (4 broken, 2 fixed). The added high-energy SVEB exemplar appears to attract multi-peaked Normal beats: 12 Normal -> SVEB errors, many reasons citing the high-energy SVEB exemplar (e.g. `case_0011`: "High-energy multi-peaked sustained morphology closely matches high-energy SVEB exemplar"; `case_0152`, `case_0101`, `case_0040`, `case_0135`, `case_0144`). At the same time 11 low-energy SVEBs fall back to Normal. This is the classic Normal/SVEB overlap: v3 shifted the boundary but could not separate the classes.
- Fusion over-calling improved (FP 17 -> 11) but the mechanism remains the same: TP vs FP feature means are energy 7.83 vs 8.56, amplitude_sum 18.11 vs 19.01, amp50 8.87 vs 7.27, argmax 0.52 vs 8.27, later-peak 0.84 vs 0.72. In 11 Fusion false positives, reasons mention "early" 9, "late" 7, "distinct" 6, "hybrid" 6. Both Fusion exemplars still peak at sample 0 plus a later wave, so genuine later-peak Fusions (`argmax` 41.7 mean in missed cases) remain under-recognized.
- v3 uses the same numeric feature vector as v2 (`extract_features_v2`); differences are prompt text, ontology/feature labels, 9 vs 8 exemplars, mean profiles, and the explicit anti-Fusion-overcall rule. Unlike v1 -> v2, no numeric feature definitions changed.

### 5.3 Reasoning patterns: exemplar anchoring remains

- The word **"exemplar"** appears in **52/160** v3 reasons (10/58 errors), up from 31/160 in v2. This is direct evidence that the model is doing prototype/template matching against the few-shot examples rather than independent waveform reasoning.
- "energy" appears in 98/160 reasons (41/58 errors) and "peak" in 107/160 (35/58 errors); "area" disappears only because the prompt renamed it `amplitude_sum`. The model still leans on a handful of scalar features.
- The wide-BBB warning worked for two extreme wide class-0 beats, but `case_0085` (true Fusion, energy 85, above50 149, argmax 159) was called Normal with "structured like class-0 wide BBB beat" - showing the new prior can also pull extreme later-peak Fusion into Normal.

### 5.4 Confidence calibration

| Metric | v1 | v2 | v3 |
|---|---:|---:|---:|
| Mean confidence correct | 0.796 | 0.754 | **0.720** |
| Mean confidence wrong | 0.672 | 0.679 | **0.603** |
| Wrong answers with conf >= 0.80 | 21 | 13 | **4** |
| Wrong answers with conf >= 0.90 | 6 | 6 | **1** |
| Accuracy when conf > 0.75 | 0.692 | 0.708 | **0.907** |

v3 confidence bins: <=0.55 accuracy 31.7% (n=41); 0.55-0.65 65.7% (n=35); 0.65-0.75 65.9% (n=41); 0.75-0.85 92.3% (n=26); >0.85 88.2% (n=17). Calibration is clearly better and the high-confidence slice is finally useful, but confidence is still heuristic and the base accuracy is only 63.75%, so it cannot be treated as a clinical abstention guarantee.

### 5.5 Token / time cost

| Metric | v1 | v2 | v3 |
|---|---:|---:|---:|
| Input tokens | 161,661 (incl. repair) | 144,348 | **181,152** |
| Output tokens | 6,140 | 5,976 | **6,178** |
| Reasoning tokens | 430,744 | 253,398 | **388,871** |
| Total tokens | ~598.5k | ~403.7k | **~576.2k** |
| Sum of LLM call times | ~2,654 s | ~1,426 s | **~2,270 s** |
| Missing cases | 1 (manual repair) | 0 | **0** |
| Reported cost | 0.0 | 0.0 | **0.0** |

v3's longer prompt and more detailed instructions increased token use over v2 (and reasoning tokens) while delivering only a non-significant +3.75 accuracy points. All 20 batches returned 8/8 cases; no repair was needed.

---

## 6. Remaining error sources and verdict

1. **Normal <-> SVEB is the dominant residual error (23/58 errors = 40%):** 12 Normal -> SVEB and 11 SVEB -> Normal. These groups overlap in single-beat morphology; SVEB is defined partly by prematurity, which is unobservable without RR/rhythm context, and the coarse 25-point summary cannot resolve subtle P-wave/early-QRS differences. Adding a high-energy SVEB exemplar moved errors from one side to the other rather than separating the classes.
2. **SVEB is intrinsically heterogeneous:** 17/22 SVEB errors are very low energy (<10; called Normal/Fusion), while 5/22 are wide/high-energy beats (aberrated APB-like) called VEB. AAMI S includes aberrated atrial premature beats, but no aberrated/wide SVEB exemplar was supplied; v3 only names the subtype in the ontology.
3. **Fusion decisions are still template-like:** both Fusion exemplars are early-peak + later-wave; precision improved as the model became more conservative, but the remaining 11 false positives and 9 false negatives are mostly beats that do or do not match that single timing pattern. True Fusion error means: energy 17.3, argmax 41.6, later-peak 0.31, mid-share 0.32; correct Fusion means: energy 7.8, argmax 0.52, later-peak 0.84, mid-share 0.49.
4. **VEB errors are now limited (9/40) but structured:** 4 low-energy/narrow VEBs called Normal and 5 moderate-energy early-peak VEBs called Fusion. Wide high-energy VEBs are reliably caught; AAMI-N wide beats are still mistaken for VEB in 3/5 cases.
5. **Information bottleneck:** the LLM never sees the 187-sample waveform; it reasons over hand-computed scalars, a 25-point interpolated profile, and 9 training exemplars. The v3 prompt fixed real scientific errors (AAMI N ontology, feature names, misleading priors), and those fixes helped VEB/Normal, but they cannot add the missing spatial morphology or rhythm context. Confidence remains an LLM self-report, not a calibrated probability.

**Verdict:** v3 is the strongest pure-text prompt so far: **63.75% accuracy / 0.6323 macro-F1**, a meaningful improvement over v1 and a smaller, statistically non-significant improvement over v2. It is still **25 accuracy points and 0.255 macro-F1 below the CNN ensemble** on the same 160 beats. Further prompt-only tuning has diminishing returns; the realistic paths are (a) multimodal waveform input (not available in the approved text-only model), or (b) a hybrid where the CNN supplies predictions/probabilities/SHAP and the LLM only explains or routes uncertain cases.

---

## 7. Scientific limitations of this iteration

- **Benchmark-informed revision (optimism risk):** v3 was designed after inspecting errors on the same 160 pilot beats. The pilot is therefore no longer an untouched holdout for v3. Any deployment claim needs an independent test set; the paired comparisons remain valid descriptions of these runs, but v3's absolute score is likely somewhat optimistic.
- **Prior leakage:** the prompt states the evaluation is exactly 40/class. That is true for this stratified benchmark, not for clinical deployment, and should not be baked into a deployed prompt.
- **Bundled changes:** v3 vs v2 changes several prompt components at once (ontology, feature labels, exemplar set, mean profiles, anti-Fusion warning). The improvement cannot be attributed cleanly to one component; v2 vs v3 does hold the numeric feature values fixed.
- **Small n / single run:** 160 beats (40/class); 95% Wilson interval around 63.75% is roughly +/-7.4 percentage points; each prompt version was run once. The v2 -> v3 paired difference (+6 net cases) is not significant.
- **Label ambiguity:** ground truth is the project's AAMI mapping of MIT-BIH annotations, not independent clinical adjudication; some single-beat labels are borderline (e.g. aberrated SVEB vs VEB, low-amplitude Fusion vs Normal).
- **No rhythm context:** prematurity and beat-to-beat context, part of the clinical definition of S and V ectopy, are absent from every prompt version.

---

---

## 8. Files

- `PROMPT_V3_AUDIT_REPORT.md` - this document (scientific audit of v2, v3 changes, v3 results)
- `results_v3\report.md`, `evaluation.json`, `evaluation_merged.csv` - v3 metrics and per-case table
- `results_v3\v1_v2_v3_vs_cnn.png` - comparison figure
- `results_v3\error_analysis_enriched.csv` - per-case features, v3 prediction, correctness and v2 history
- `results_v3\raw\` - all v3 prompts, responses and CLI event logs
- `results_v3\batches\batch_*.json` - per-batch structured predictions and token metadata
- Scripts: `ecg_case_features_v3.py`, `make_pilot_v3.py`, `run_llm_pilot_v3.py`, `evaluate_llm_v3.py`, `analyze_errors_v3.py`
- Earlier audit: `PROMPT_AND_ERROR_ANALYSIS.md` (v1), `PROMPT_V2_REPORT.md` (v2)
