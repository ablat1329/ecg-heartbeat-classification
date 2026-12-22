# Prompt-v3 LLM ECG pilot — evaluation report

- Blind cases: 160; valid v3 predictions: 160
- Same 160 case IDs / rows / hidden labels as v1/v2. Model: `opencode-go/deepseek-v4.1-flash`.

## Headline comparison (same 160 balanced blind beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM prompt v3 (scientific audit revision)** | **0.6375** | **0.6375** | **0.6323** |
| LLM prompt v2 (first revision) | 0.6000 | 0.6000 | 0.5958 |
| LLM prompt v1 (original) | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |

## Per-class F1 (v3 vs v2 vs v1 vs CNN)

| Class | v3 F1 | v2 F1 | v1 F1 | CNN F1 | v3 precision | v3 recall |
|---|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.537 | 0.487 | 0.388 | 0.860 | 0.524 | 0.550 |
| 1 SVEB | 0.507 | 0.533 | 0.416 | 0.873 | 0.581 | 0.450 |
| 2 VEB | 0.729 | 0.658 | 0.519 | 0.929 | 0.689 | 0.775 |
| 3 Fusion | 0.756 | 0.705 | 0.676 | 0.889 | 0.738 | 0.775 |

## Predicted class distribution (true = 40 each)

- v1: {0: 58, 1: 37, 2: 37, 3: 28}
- v2: {0: 38, 1: 35, 2: 39, 3: 48}
- v3: {0: 42, 1: 31, 2: 45, 3: 42}

## Confusion matrices (rows true 0..3, cols pred 0..3)

v1:
```text
[[19 10 10  1]
 [20 16  4  0]
 [ 8  8 20  4]
 [11  3  3 23]]
```
v2:
```text
[[19  8  7  6]
 [ 9 20  4  7]
 [ 4  6 26  4]
 [ 6  1  2 31]]
```
v3:
```text
[[22 12  5  1]
 [11 18  6  5]
 [ 4  0 31  5]
 [ 5  1  3 31]]
```
CNN:
```text
[[40  0  0  0]
 [ 8 31  1  0]
 [ 1  0 39  0]
 [ 4  0  4 32]]
```

## v3 classification report

```text
precision    recall  f1-score   support

      Normal       0.52      0.55      0.54        40
        SVEB       0.58      0.45      0.51        40
         VEB       0.69      0.78      0.73        40
      Fusion       0.74      0.78      0.76        40

    accuracy                           0.64       160
   macro avg       0.63      0.64      0.63       160
weighted avg       0.63      0.64      0.63       160
```

## Confidence stats v3

```text
{
  "mean_conf_correct": 0.7200980392156865,
  "mean_conf_wrong": 0.6027586206896554,
  "n_wrong_conf_ge_0.8": 4,
  "n_wrong_conf_ge_0.9": 1,
  "accuracy_conf_gt_0.75": 0.9069767441860465
}
```
