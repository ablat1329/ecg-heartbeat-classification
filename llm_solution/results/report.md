# LLM ECG pilot — evaluation report

- Blind cases: 160; valid LLM predictions: 160

## Headline comparison (same beats)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| DeepSeek LLM (feature-case prompt) | 0.4875 | 0.4875 | 0.4998 |
| CNN ensemble (same beats) | 0.8875 | 0.8875 | 0.8877 |
| Majority baseline (always Normal) | 0.2500 | 0.2500 | 0.1000 |

## Per-class F1

| Class | LLM precision | LLM recall | LLM F1 | CNN F1 |
|---|---:|---:|---:|---:|
| 0 Normal | 0.328 | 0.475 | 0.388 | 0.860 |
| 1 SVEB | 0.432 | 0.400 | 0.416 | 0.873 |
| 2 VEB | 0.541 | 0.500 | 0.519 | 0.929 |
| 3 Fusion | 0.821 | 0.575 | 0.676 | 0.889 |

## LLM classification report

```text
precision    recall  f1-score   support

      Normal       0.33      0.47      0.39        40
        SVEB       0.43      0.40      0.42        40
         VEB       0.54      0.50      0.52        40
      Fusion       0.82      0.57      0.68        40

    accuracy                           0.49       160
   macro avg       0.53      0.49      0.50       160
weighted avg       0.53      0.49      0.50       160
```

## CNN classification report (same beats)

```text
precision    recall  f1-score   support

      Normal       0.75      1.00      0.86        40
        SVEB       1.00      0.78      0.87        40
         VEB       0.89      0.97      0.93        40
      Fusion       1.00      0.80      0.89        40

    accuracy                           0.89       160
   macro avg       0.91      0.89      0.89       160
weighted avg       0.91      0.89      0.89       160
```
