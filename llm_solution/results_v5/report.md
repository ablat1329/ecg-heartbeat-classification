# Prompt-v5 (dual-retrieval) LLM ECG pilot - evaluation report

- Blind cases: 160; valid v5 predictions: 160
- Same 160 case IDs / hidden labels as v1-v4. Model: `opencode-go/deepseek-v4.1-flash`.

## Headline comparison (same 160 balanced blind beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM prompt v5 (waveform + summary retrieval)** | **0.8812** | **0.8813** | **0.8813** |
| Retrieval-only waveform kNN11 (raw187 cosine) | 0.9000 | 0.9000 | 0.9003 |
| Retrieval-only summary kNN11 | 0.8000 | 0.8000 | 0.8008 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |
| LLM prompt v4 (summary retrieval only) | 0.8125 | 0.8125 | 0.8122 |
| LLM prompt v3 (text-only) | 0.6375 | 0.6375 | 0.6323 |
| LLM prompt v2 | 0.6000 | 0.6000 | 0.5958 |
| LLM prompt v1 | 0.4875 | 0.4875 | 0.4998 |

## Per-class F1 (v5 vs waveform kNN vs v4 vs CNN)

| Class | v5 F1 | wave kNN F1 | summary kNN F1 | v4 F1 | CNN F1 | v5 precision | v5 recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.884 | 0.914 | 0.769 | 0.795 | 0.860 | 0.826 | 0.950 |
| 1 SVEB | 0.861 | 0.895 | 0.740 | 0.730 | 0.873 | 0.969 | 0.775 |
| 2 VEB | 0.876 | 0.889 | 0.837 | 0.847 | 0.929 | 0.796 | 0.975 |
| 3 Fusion | 0.904 | 0.904 | 0.857 | 0.877 | 0.889 | 1.000 | 0.825 |

## Predicted class distribution (true = 40 each)

- v1: {0: 58, 1: 37, 2: 37, 3: 28}
- v2: {0: 38, 1: 35, 2: 39, 3: 48}
- v3: {0: 42, 1: 31, 2: 45, 3: 42}
- v4: {0: 48, 1: 34, 2: 45, 3: 33}
- v5: {0: 46, 1: 32, 2: 49, 3: 33}
- waveform kNN11: {0: 41, 1: 36, 2: 50, 3: 33}
- summary kNN11: {0: 51, 1: 33, 2: 46, 3: 30}

## Confusion matrices (rows true 0..3, cols pred 0..3)

v4:
```text
[[35  4  1  0]
 [10 27  2  1]
 [ 2  2 36  0]
 [ 1  1  6 32]]
```
v5:
```text
[[38  1  1  0]
 [ 7 31  2  0]
 [ 1  0 39  0]
 [ 0  0  7 33]]
```
waveform kNN11:
```text
[[37  2  1  0]
 [ 4 34  2  0]
 [ 0  0 40  0]
 [ 0  0  7 33]]
```
CNN:
```text
[[40  0  0  0]
 [ 8 31  1  0]
 [ 1  0 39  0]
 [ 4  0  4 32]]
```

## v5 vs retrieval channels

```text
{
  "vs_waveform_knn": {
    "n_same": 155,
    "agreement_rate": 0.96875,
    "acc_when_same": 0.9032258064516129,
    "n_diff": 5,
    "acc_when_diff": 0.2,
    "llm_right_wave_wrong": 1,
    "llm_wrong_wave_right": 4
  },
  "wave_and_summary_conflicts": 27,
  "wave_right_in_conflicts": 20,
  "summary_right_in_conflicts": 4,
  "llm_right_in_conflicts": 17
}
```

## v5 classification report

```text
precision    recall  f1-score   support

      Normal       0.83      0.95      0.88        40
        SVEB       0.97      0.78      0.86        40
         VEB       0.80      0.97      0.88        40
      Fusion       1.00      0.82      0.90        40

    accuracy                           0.88       160
   macro avg       0.90      0.88      0.88       160
weighted avg       0.90      0.88      0.88       160
```

## Confidence stats v5

```text
{
  "mean_conf_correct": 0.8991489361702127,
  "mean_conf_wrong": 0.7373684210526317,
  "n_wrong_conf_ge_0.8": 8,
  "n_wrong_conf_ge_0.9": 2,
  "accuracy_conf_gt_0.75": 0.9323308270676691
}
```
