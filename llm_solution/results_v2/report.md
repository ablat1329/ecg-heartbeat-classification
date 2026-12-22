# Prompt-v2 LLM ECG pilot — evaluation report

- Blind cases: 160; valid v2 predictions: 160
- Same 160 case IDs / rows / hidden labels as v1. Model: `opencode-go/deepseek-v4.1-flash`.

## Headline comparison (same 160 balanced blind beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM prompt v2 (revised)** | **0.6000** | **0.6000** | **0.5958** |
| LLM prompt v1 (original) | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |

## Per-class F1 (v2 vs v1 vs CNN)

| Class | v2 F1 | v1 F1 | CNN F1 | v2 recall | v2 precision |
|---|---:|---:|---:|---:|---:|
| 0 Normal | 0.487 | 0.388 | 0.860 | 0.475 | 0.500 |
| 1 SVEB | 0.533 | 0.416 | 0.873 | 0.500 | 0.571 |
| 2 VEB | 0.658 | 0.519 | 0.929 | 0.650 | 0.667 |
| 3 Fusion | 0.705 | 0.676 | 0.889 | 0.775 | 0.646 |

## v2 confusion matrix (rows true 0..3, cols pred 0..3)

```text
[[19  8  7  6]
 [ 9 20  4  7]
 [ 4  6 26  4]
 [ 6  1  2 31]]
```

## v2 classification report

```text
precision    recall  f1-score   support

      Normal       0.50      0.47      0.49        40
        SVEB       0.57      0.50      0.53        40
         VEB       0.67      0.65      0.66        40
      Fusion       0.65      0.78      0.70        40

    accuracy                           0.60       160
   macro avg       0.60      0.60      0.60       160
weighted avg       0.60      0.60      0.60       160
```

## Confidence stats v2

```text
{
  "mean_conf_correct": 0.7542708333333333,
  "mean_conf_wrong": 0.6793750000000001,
  "n_wrong_conf_ge_0.8": 13,
  "accuracy_conf_gt_0.75": 0.7083333333333334
}
```
