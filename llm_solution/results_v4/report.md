# Prompt-v4 (retrieval-augmented) LLM ECG pilot - evaluation report

- Blind cases: 160; valid v4 predictions: 160
- Same 160 case IDs / hidden labels as v1-v3. Model: `opencode-go/deepseek-v4.1-flash`.

## Headline comparison (same 160 balanced blind beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM prompt v4 (retrieval-augmented)** | **0.8125** | **0.8125** | **0.8122** |
| Retrieval-only kNN11 baseline | 0.8000 | 0.8000 | 0.8008 |
| LLM prompt v3 (feature-only) | 0.6375 | 0.6375 | 0.6323 |
| LLM prompt v2 | 0.6000 | 0.6000 | 0.5958 |
| LLM prompt v1 | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |

## Per-class F1 (v4 vs retrieval vs v3 vs CNN)

| Class | v4 F1 | kNN F1 | v3 F1 | CNN F1 | v4 precision | v4 recall | kNN recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.795 | 0.769 | 0.537 | 0.860 | 0.729 | 0.875 | 0.875 |
| 1 SVEB | 0.730 | 0.740 | 0.507 | 0.873 | 0.794 | 0.675 | 0.675 |
| 2 VEB | 0.847 | 0.837 | 0.729 | 0.929 | 0.800 | 0.900 | 0.900 |
| 3 Fusion | 0.877 | 0.857 | 0.756 | 0.889 | 0.970 | 0.800 | 0.750 |

## Predicted class distribution (true = 40 each)

- v1: {0: 58, 1: 37, 2: 37, 3: 28}
- v2: {0: 38, 1: 35, 2: 39, 3: 48}
- v3: {0: 42, 1: 31, 2: 45, 3: 42}
- v4: {0: 48, 1: 34, 2: 45, 3: 33}
- kNN11: {0: 51, 1: 33, 2: 46, 3: 30}

## Confusion matrices (rows true 0..3, cols pred 0..3)

v3:
```text
[[22 12  5  1]
 [11 18  6  5]
 [ 4  0 31  5]
 [ 5  1  3 31]]
```
v4:
```text
[[35  4  1  0]
 [10 27  2  1]
 [ 2  2 36  0]
 [ 1  1  6 32]]
```
kNN11:
```text
[[35  4  1  0]
 [11 27  2  0]
 [ 3  1 36  0]
 [ 2  1  7 30]]
```
CNN:
```text
[[40  0  0  0]
 [ 8 31  1  0]
 [ 1  0 39  0]
 [ 4  0  4 32]]
```

## v4 vs retrieval hints

```text
{
  "n_same": 152,
  "agreement_rate": 0.95,
  "acc_when_same": 0.8289473684210527,
  "n_diff": 8,
  "acc_when_diff": 0.5,
  "llm_right_knn_wrong": 4,
  "llm_wrong_knn_right": 2
}
```

## v4 classification report

```text
precision    recall  f1-score   support

      Normal       0.73      0.88      0.80        40
        SVEB       0.79      0.68      0.73        40
         VEB       0.80      0.90      0.85        40
      Fusion       0.97      0.80      0.88        40

    accuracy                           0.81       160
   macro avg       0.82      0.81      0.81       160
weighted avg       0.82      0.81      0.81       160
```

## Confidence stats v4

```text
{
  "mean_conf_correct": 0.8099230769230769,
  "mean_conf_wrong": 0.676,
  "n_wrong_conf_ge_0.8": 7,
  "n_wrong_conf_ge_0.9": 3,
  "accuracy_conf_gt_0.75": 0.8981481481481481
}
```
