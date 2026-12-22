# LLM-Based ECG Heartbeat Classification — Isolated Pilot

**Research question:** Can a *pure LLM prompting* classifier (no task-specific training, no CNN) classify 187-sample ECG heartbeats into the 4 project classes (Normal, SVEB, VEB, Fusion) competitively with the deep-learning solution?

**Current verdict (v1–v6 + full test):** pure text-only prompting peaks at **63.75% accuracy / 0.6323 macro-F1** (v3) on the 160-beat balanced pilot versus the CNN's 88.75% / 0.8877. Retrieval-augmented v4–v6 reach 81.25–90.62% on that pilot, but this is nearest-neighbor retrieval wrapped by the LLM, not LLM ECG reasoning. On the full **20,284-beat official test set**, the actual LLM v6 run (882 calls) reaches **92.16% accuracy / 86.69% balanced accuracy / 0.7078 macro-F1** vs the CNN's **98.54% / 89.64% / 0.9059** — the pilot win over CNN was a balanced-sampling artifact. v7 is an offline Normal-guard proposal only (no v7 LLM calls).

| Version | Setting | Accuracy | Macro-F1 |
|---|---|---:|---:|
| v1 | 160 balanced pilot, text-only | 0.4875 | 0.4998 |
| v2 | 160 balanced pilot, text-only | 0.6000 | 0.5958 |
| v3 | 160 balanced pilot, text-only, scientific audit | 0.6375 | 0.6323 |
| v4 | 160 balanced pilot, summary-feature retrieval | 0.8125 | 0.8122 |
| v5 | 160 balanced pilot, dual retrieval (LLM discretion) | 0.8812 | 0.8813 |
| v6 | 160 balanced pilot, waveform-authoritative rule | 0.9062 | 0.9066 |
| **v6 actual** | **full official 4-class test, 20,284 beats, 882 LLM calls** | **0.9216** | **0.7078** |
| CNN | same full test / same 160-beat pilot | 0.9854 / 0.8875 | 0.9059 / 0.8877 |
| v7 | **offline proposal only (no LLM run)** | projected 0.9446 | projected 0.7618 |

**v1 result (historical):** Feasible to run, but **not competitive**. On the blind 160-beat balanced pilot the LLM reached **48.75% accuracy / 0.4998 macro-F1**, versus **88.75% / 0.8877** for the CNN ensemble on the exact same beats. It is above the majority/random baseline (25% accuracy / 0.10 macro-F1) but far below the CNN.

**Prompt v2 revision (results in `results_v2\`, v1 preserved in `results\`):** after fixing prompt issues (balanced prior, 8 diverse exemplars, corrected feature guidance, robust width features, completeness checks) the LLM improved to **60.00% accuracy / 0.5958 macro-F1** on the same 160 blind beats (+11.25 accuracy points, +9.6 macro-F1 points; still below CNN 88.75% / 0.8877). See `PROMPT_V2_REPORT.md` for the full comparison and `PROMPT_AND_ERROR_ANALYSIS.md` for the original prompt audit.

**Prompt v3 scientific-audit revision (results in `results_v3\`, v1/v2 preserved):** after auditing the v2 prompt for scientific correctness (AAMI-N includes wide BBB beats, exact feature semantics, exemplar/template issues, prematurity caveat) the LLM reached **63.75% accuracy / 0.6323 macro-F1** on the same 160 blind beats (v2 -> v3 paired fixes 14 / breaks 8, p=0.286; still below CNN 88.75% / 0.8877). VEB F1 0.729, Fusion 0.756, Normal 0.537, SVEB 0.507. Full audit, error-source analysis, v3 results and limitations: `PROMPT_V3_AUDIT_REPORT.md`.

**Prompt v4 retrieval-augmented revision (results in `results_v4\`, v1-v3 preserved):** v4 adds targeted boundary exemplars (moderate/high-energy Normal, wide aberrated SVEB, early+late VEB, later-dominant high-energy Fusion) plus training-only per-case kNN retrieval clues (`nearest3`, `knn11_weighted_votes`). Result: **81.25% accuracy / 0.8122 macro-F1** on the same 160 blind beats (v3 -> v4 paired fixes 36 / breaks 8, p<0.001), vs retrieval-only kNN11 80.00% / 0.8008 and CNN 88.75% / 0.8877. The LLM agrees with kNN on 152/160 cases and adds a net +2 cases via morphology overrides; this is retrieval-augmented, not text-only, LLM classification. See `PROMPT_V4_REPORT.md`.

**Prompt v5/v6 dual-retrieval revisions (results in `results_v5\`, `results_v6\`; v1-v4 preserved):** v5 adds a second training-only retrieval channel over the raw normalized 187-sample waveform (cosine kNN11; retrieval-only baseline **90.00% / 0.9003**, already above CNN on the pilot). With LLM discretion v5 scored **88.12% / 0.8813** (it wrongly overrode retrieval on 4 weak-vote cases); v6 makes waveform retrieval authoritative with one strict summary-rescue exception and reaches **90.62% accuracy / 0.9066 macro-F1** on the same 160 beats, vs CNN 88.75% / 0.8877. v6 matches the deterministic rule on 160/160 and raw waveform kNN11 on 159/160. Important: this is a retrieval system wrapped by an LLM, not LLM ECG reasoning; nearest-neighbor distances are near zero (train/test near-duplicate beats), so the 90% does not demonstrate generalization to new patients. See `PROMPT_V5_V6_REPORT.md`.

**Full 4-class test set (20,284 beats; class 4 excluded):** the actual LLM run on every beat (882 calls, 20,284/20,284 valid, 0 missing, ~20.7 min, cost 0) gets **92.16% accuracy / 86.69% balanced accuracy / 0.7078 macro-F1**; the exact computed v6 rule gets 92.07% / 86.56% / 0.7049; CNN gets **98.54% / 89.64% / 0.9059**. The actual LLM matches the deterministic rule on 99.84% of beats. Accuracy is inflated by 89.3% Normal prevalence; LLM over-predicts SVEB, VEB and Fusion (minority precision 0.40/0.69/0.42). The 160-beat pilot win over CNN was a balanced-sampling artifact. See `FULLTEST_V6_REPORT.md`.

**v7 proposal (documented offline, NOT run):** `V7_NORMAL_GUARD_PROPOSAL.md` proposes a Normal-protective guard after the v6 rule (if v6 predicts abnormal but summary retrieval says Normal and waveform max vote <0.80, predict Normal). Offline projection on the saved v6 full-test predictions: accuracy 94.46%, balanced accuracy 84.83%, macro-F1 0.7618, Normal-as-abnormal errors 1,358 -> 827; trade-off: minority recall/balanced accuracy lower. **No v7 LLM calls were made.** Artifacts in `results_v7_offline\`.

![Prompt progression on the 160-beat balanced pilot](results_v6/v1_to_v6_vs_baselines.png)

*Prompt revisions v1–v6 vs retrieval baselines and CNN on the same 160 blind balanced beats. v4–v6 are retrieval-augmented; the pilot margin over CNN did not transfer to the full test.*

![Actual LLM v6 vs CNN on the full 20,284-beat test](results_fulltest_v6_llm/fulltest_llm_vs_cnn.png)

*Full 4-class official test (20,284 beats): actual LLM v6 run vs CNN confusion matrices (accuracy 92.16% / macro-F1 0.7078 vs 98.54% / 0.9059).*

Everything for this experiment lives in this folder; no existing project files were modified (only new folders/reports were added, plus README documentation updates).
Model used: **only `opencode-go/deepseek-v4.1-flash`** through the installed OpenCode CLI (`opencode run`). No Anthropic/other API was used.

---

## 1. Experimental design (v1 pilot)

| Item | Detail |
|---|---|
| Data | Official test CSV (`data\mitbih_test.csv`), 4-class subset (class 4 excluded, as in the CNN project reports) |
| Pilot sample | **160 blind beats = 40 per class** (random stratified, seed 42, shuffled case IDs) |
| Labels | Hidden from LLM; stored separately in `results\ground_truth.csv` |
| Few-shot examples | 4 labeled beats (1 per class) drawn **only from the official training CSV** (`results\fewshot_examples.json`), included in every prompt |
| Prompt input per beat | Clinical-style feature summary computed from the raw 187 samples: amplitude stats, QRS-like width at 50%/80% of peak, local peaks, 7-segment means/maxima, slopes, zero crossings, early/middle/late energy shares, and a 20-point condensed waveform profile |
| Prompt | Role as cardiologist/ECG annotator + class rubric/definitions + reasoning hints + 4 labeled typical examples + 8 blind cases per call; strict JSON schema output (`case_id`, `predicted_class`, `confidence`, short `reason`) |
| Batching | 8 cases per LLM call → 20 batches; 3 parallel workers; missing case re-run separately |
| Output/temperature | CLI run per batch; final answers parsed from strict JSON; raw prompt/response/events saved under `results\raw\` |

**Blindness/leakage guard:** cases contain no labels; few-shot examples come from training data only; the CLI calls run in an empty working directory (`_call_cwd`) and the prompt forbids tool/file use. Raw events are saved for audit.

---

## 2. Results — v1 (historical)

### Headline comparison (same 160 balanced blind beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **DeepSeek LLM (feature-case prompt)** | **0.4875** | **0.4875** | **0.4998** |
| **CNN ensemble (same beats)** | **0.8875** | **0.8875** | **0.8877** |
| Majority baseline (always Normal) | 0.2500 | 0.2500 | 0.1000 |

Note: CNN accuracy on this balanced pilot (88.75%) is lower than its full-test accuracy (98.54% / 0.9059 macro-F1) because the balanced pilot contains 25% Fusion and 25% SVEB instead of the natural ~0.7% / 2.5%; this is the correct apples-to-apples difficulty comparison. Even against the CNN on these hard balanced beats, the LLM is ~40 accuracy points lower.

### Per-class performance

| Class | LLM precision | LLM recall | LLM F1 | CNN F1 (same beats) |
|---|---:|---:|---:|---:|
| 0 Normal | 0.328 | 0.475 | 0.388 | 0.860 |
| 1 SVEB | 0.432 | 0.400 | 0.416 | 0.873 |
| 2 VEB | 0.541 | 0.500 | 0.519 | 0.929 |
| 3 Fusion | 0.821 | 0.575 | **0.676** | 0.889 |

**LLM confusion matrix** (rows = true 0..3 Normal/SVEB/VEB/Fusion, columns = predicted):

```
[[19, 10, 10,  1],    # true Normal: only 19/40 correct
 [20, 16,  4,  0],    # true SVEB: 20 misclassified as Normal
 [ 8,  8, 20,  4],    # true VEB: spread across classes
 [11,  3,  3, 23]]    # true Fusion: 23/40 correct, 11 misclassified as Normal
```

![LLM vs CNN comparison](results/llm_vs_cnn_comparison.png)

### Observations / failure modes
- **LLM does learn signal from the case text:** 48.75% vs 25% random/majority and macro-F1 0.50 vs 0.10 — clearly above chance.
- **Fusion is the LLM's best class** (F1 0.676, 23/40 recall) because the rubric's "mixed morphology" cues match distinctive mid-beat profiles.
- **Normal is badly under-recognized** (recall 47.5%): the LLM over-predicts minority classes (predicted 58 Normal, 37 SVEB, 37 VEB, 28 Fusion) and labels 21/40 true Normals as SVEB or VEB. It treats minor feature fluctuations as pathology.
- **SVEB remains hard** for both models (LLM recall 40%; the CNN on the same balanced beats gets F1 0.873, showing how much learned convolutional features help).
- **Confidence is weakly informative:** mean confidence for correct LLM answers 0.796 vs 0.672 for wrong ones.
- Root cause: the LLM never sees the actual waveform; it reasons over a compressed feature list, has no convolutional shift/scale invariance, no ECG-specific training, and a text rubric cannot capture beat-level morphological decision boundaries for 187 samples.

---

## 3. Token usage / cost / time (v1)

| Metric | Value |
|---|---|
| Model | `opencode-go/deepseek-v4.1-flash` only |
| Batches | 20 (8 cases each) + 1 missing-case repair (10.6 s) |
| Input tokens (20 batches) | 160,545 |
| Output tokens (20 batches) | 6,096 |
| Reasoning tokens (20 batches) | 429,421 |
| Repair call | 1,116 input / 44 output / 1,323 reasoning |
| Reported cost | **0.0** (OpenCode Go) |
| Sum of LLM call durations | 2,643 s sequential ≈ 44 min (wall time much lower with 3 parallel workers; ~20 min) |
| Per-call latency | mostly 30–210 s per 8-case batch (batch 13 timed out at 360 s and succeeded at 210 s on retry with 600 s timeout) |

The large reasoning-token count (429k) shows how expensive LLM reasoning is per 8 cases compared with a CNN doing thousands of inferences per second on CPU.

---

## 4. Why pure text-only LLM prompting is not competitive here

This mirrors the insurance classification discussion: LLM-with-prompts works well when the case is **natural-language/structured text** (claims, policy clauses, emails, reports). An ECG beat is a **187-point continuous waveform**; compressing it to text features loses subtle shape information (QRS width/amplitude nuances, P/T morphology, SVEB vs Normal overlap). Without seeing the waveform as a high-resolution image (multimodal VLM) or learning convolutional filters, the LLM is reasoning mostly from a handful of statistics. It also cannot be calibrated/validated as reliably and costs ~0 cost here but huge token/time overhead per case.

**Best realistic use of an LLM in this pipeline:** hybrid — CNN produces calibrated probabilities + SHAP evidence; LLM reviews uncertain/flagged beats, writes clinical rationale from structured features, or routes cases for human review. Pure LLM is a useful baseline/exploratory tool, not a replacement for the 98.54% / 0.9059 CNN ensemble.

---

## 5. Files

| Path | Description |
|---|---|
| `ecg_case_features.py` | Waveform → compact clinical feature case text + 20-point profile |
| `make_pilot_dataset.py` | Builds 160 blind cases, ground truth, few-shot examples |
| `run_llm_pilot.py` | Calls OpenCode CLI `opencode-go/deepseek-v4.1-flash` in batches, parses JSON, resumes/retries |
| `repair_missing_case.py` | Re-ran the single omitted case (`case_0144`) |
| `evaluate_llm.py` | Metrics vs same-beat CNN ensemble & majority baseline |
| `results\pilot_cases.txt` | 160 blind case texts (labels hidden) |
| `results\ground_truth.csv` | True labels (kept separate from LLM input) |
| `results\llm_predictions.csv` | LLM predicted class, confidence, reason per case |
| `results\evaluation_merged.csv` | Ground truth + LLM + CNN predictions merged |
| `results\evaluation.json` / `report.md` | Full metrics, confusion matrices, per-class report |
| `results\raw\` | Every prompt, response and CLI event (token/cost audit) |
| `results\batches\batch_*.json` | Per-batch structured predictions + token/cost metadata |
| `results\run_summary.json` | Combined run totals |
| `results\llm_vs_cnn_comparison.png` | Comparison figure (confusion matrices + per-class F1) |
| `PROMPT_AND_ERROR_ANALYSIS.md` | Detailed prompt-bug and misclassification-pattern audit with feature evidence |
| `analyze_errors.py` | Recomputes the enriched error-analysis table (`results\error_analysis_enriched.csv`) |
| `results\error_analysis_enriched.csv` | Per-case features + LLM prediction + correctness/enriched analysis |
| `PROMPT_V2_REPORT.md`, `results_v2\` | Prompt v2 comparison report, v2 prompts/responses/predictions/metrics/error analysis |
| `PROMPT_V3_AUDIT_REPORT.md`, `results_v3\` | Scientific audit of v2 + v3 prompt/results, error-source analysis, limitations |
| `ecg_case_features_v2.py`, `ecg_case_features_v3.py` | v2 boundary-robust features; v3 scientifically precise feature labels |
| `make_pilot_v2.py`, `run_llm_pilot_v2.py`, `evaluate_llm_v2.py` | Prompt v2 data/run/eval scripts |
| `make_pilot_v3.py`, `run_llm_pilot_v3.py`, `evaluate_llm_v3.py` | Prompt v3 data/run/eval scripts |
| `analyze_errors_v2.py`, `analyze_errors_v3.py` | v2/v3 enriched error-analysis scripts |
| `PROMPT_V4_REPORT.md`, `results_v4\` | Retrieval-augmented v4 report, retrieval hints, prompts/responses/metrics/error analysis |
| `ecg_case_features_v4.py`, `make_pilot_v4.py`, `run_llm_pilot_v4.py`, `evaluate_llm_v4.py`, `analyze_errors_v4.py` | v4 feature text, retrieval index/data build, run, evaluation and error-analysis scripts |
| `PROMPT_V5_V6_REPORT.md`, `results_v5\`, `results_v6\` | Dual-retrieval v5/v6 reports, prompts (in `raw\`), retrieval hints, metrics, error analysis, caveats |
| `ecg_case_features_v5.py`, `make_pilot_v5.py`, `run_llm_pilot_v5.py`, `evaluate_llm_v5.py`, `analyze_errors_v5.py` | v5 dual-retrieval data/run/eval/error-analysis scripts |
| `make_pilot_v6.py`, `run_llm_pilot_v6.py`, `evaluate_llm_v6.py`, `analyze_errors_v6.py` | v6 waveform-authoritative rule data/run/eval/error-analysis scripts |
| `V7_NORMAL_GUARD_PROPOSAL.md`, `analyze_normal_guard_v7.py`, `results_v7_offline\` | v7 Normal-guard proposal + offline analysis only (no v7 LLM run) |
| `FULLTEST_V6_REPORT.md`, `results_fulltest_v6\`, `results_fulltest_v6_llm\` | Full 20,284-beat test: actual LLM v6 run (882 calls), exact rule, CNN comparison |
| `build_fulltest_llm_data.py`, `run_fulltest_llm.py`, `evaluate_fulltest_llm.py`, `fulltest_v6_rule_eval.py` | Full-test data/run/evaluation scripts |

**Reproduce:**
```powershell
python ecg_case_features.py
python make_pilot_dataset.py --n-per-class 40 --seed 42
python run_llm_pilot.py --resume --workers 3 --timeout 360
python repair_missing_case.py      # only if a case was omitted
python run_llm_pilot.py --resume --workers 1
python evaluate_llm.py
```
