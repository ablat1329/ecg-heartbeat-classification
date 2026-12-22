# Actual LLM run on full 4-class test set (20,284 beats)

- Valid LLM predictions: 20284/20284
- Model: `opencode-go/deepseek-v4.1-flash`; prompt: compact v6 deterministic rule; ~22 cases per call.

## Headline (full 4-class official test, class 4 excluded)

| Method | Accuracy | Balanced accuracy | Macro-F1 |
|---|---:|---:|---:|
| **LLM (actual full-test run)** | **0.9216** | **0.8669** | **0.7078** |
| v6 deterministic rule (computed) | 0.9207 | 0.8656 | 0.7049 |
| Waveform cosine kNN11 | 0.9190 | 0.8674 | 0.7030 |
| Summary kNN11 | 0.8515 | 0.7942 | 0.5687 |
| CNN ensemble | 0.9854 | 0.8964 | 0.9059 |

## Per-class (LLM actual vs CNN)

| Class | LLM P | LLM R | LLM F1 | CNN P | CNN R | CNN F1 |
|---|---:|---:|---:|---:|---:|---:|
| 0 Normal | 0.992 | 0.925 | 0.957 | 0.992 | 0.994 | 0.993 |
| 1 SVEB | 0.400 | 0.768 | 0.526 | 0.880 | 0.793 | 0.834 |
| 2 VEB | 0.685 | 0.948 | 0.795 | 0.961 | 0.965 | 0.963 |
| 3 Fusion | 0.415 | 0.827 | 0.553 | 0.833 | 0.833 | 0.833 |

## LLM vs rule agreement

```text
{
  "n_cases": 20284,
  "n_valid": 20284,
  "n_same_as_rule": 20252,
  "agreement_with_rule": 0.9984224018931177,
  "acc_when_same": 0.9218348805056291,
  "n_diff": 32,
  "acc_when_diff": 0.75,
  "llm_right_rule_wrong": 24,
  "llm_wrong_rule_right": 6,
  "both_wrong_diff": 2,
  "run_summary": {
    "model": "opencode-go/deepseek-v4.1-flash",
    "n_cases": 20284,
    "n_predicted": 20284,
    "total_tokens": {
      "input": 12792174,
      "output": 696118,
      "reasoning": 1647490
    },
    "total_cost": 0.0,
    "total_llm_time_sec": 12318.7,
    "batches": 882,
    "workers": 10,
    "prompt": "compact v6 deterministic rule"
  }
}
```

## LLM confusion matrix

```text
[[16760   628   573   157]
 [   86   427    40     3]
 [   34    13  1372    29]
 [   11     0    17   134]]
```

## Predicted distribution

- LLM: {0: 16891, 1: 1068, 2: 2002, 3: 323}
- rule: {0: 16873, 1: 1075, 2: 2009, 3: 327}
- CNN: {0: 18167, 1: 501, 2: 1454, 3: 162}

## LLM vs rule mismatches

```text
    case_id  true_class  predicted_class  rule_pred  wave_knn_pred  sum_knn_pred  confidence                                                          reason
case_f00318           0                1          2              2             2        0.50                  Waveform weak split SVEB/VEB tie, default SVEB
case_f00699           0                0          2              2             0        0.60              summary rescue: wave VEB=0.43, summary Normal=0.90
case_f00793           0                1          2              2             1        0.55                     Waveform tied SVEB/VEB; summary favors SVEB
case_f00921           0                0          1              1             0        0.50            Waveform Normal/SVEB tie 0.50; summary Normal, weak.
case_f00947           0                0          2              2             0        0.55                   Waveform tied Normal/VEB; summary weak Normal
case_f01155           0                0          3              3             0        0.55     Waveform tied Normal/Fusion 0.34; summary weak Normal 0.41.
case_f02818           0                1          0              0             0        0.52 Waveform SVEB 0.43 near-tie weak; summary Normal 0.83 no rescue
case_f03030           0                0          1              1             1        0.62                      waveform weak Normal, rescue not triggered
case_f03080           0                2          0              0             2        0.65             waveform weak Normal 0.56; summary VEB 0.90 rescues
case_f03199           0                0          3              3             0        0.55            Waveform tie; summary Normal below rescue threshold.
case_f03577           0                0          3              0             3        0.52                Weak waveform Normal 0.56, margin 0.25 no rescue
case_f04299           0                0          3              3             3        0.50               Waveform tied Normal/Fusion; summary below rescue
case_f04548           0                0          1              1             0        0.60      Weak waveform SVEB; summary Normal meets rescue threshold.
case_f05223           0                2          0              0             2        0.55                 waveform tie Normal/VEB; nearest VEB favors VEB
case_f05390           0                1          0              0             0        0.95                       Waveform Normal 0.88, summary Normal 0.93
case_f06400           0                0          1              1             1        0.55        Weak waveform vote; summary below 0.90 rescue threshold.
case_f09012           0                0          1              1             0        0.50           Waveform ties Normal and SVEB; summary favors Normal.
case_f09087           0                0          2              2             0        0.55                  tied waveform retrieval; summary favors Normal
case_f09806           0                0          2              2             2        0.55                      waveform Normal/VEB tie, no summary rescue
case_f09948           0                2          0              0             2        0.65                Waveform Normal weak; summary VEB rescue applies
case_f10157           0                0          2              0             2        0.60               Waveform Normal 0.60; rescue requires below 0.60.
case_f10891           0                0          2              2             0        0.50                 waveform Normal/VEB tie 0.43; no summary rescue
case_f11634           0                0          1              1             0        0.55                        waveform tie Normal/SVEB, summary Normal
case_f11743           0                0          1              1             0        0.55     Summary rescue: summary Normal 0.90 overrides weak waveform
case_f12011           0                0          2              2             0        0.55               Waveform tie Normal/VEB; summary Normal top, weak
case_f13269           0                0          1              1             0        0.55                   Waveform tie; summary slightly favors Normal.
case_f13515           0                0          1              1             0        0.55           Waveform tied Normal/SVEB 0.50; summary below rescue.
case_f14614           0                0          3              0             3        0.60                Waveform Normal at threshold; summary disagrees.
case_f16408           0                0          1              1             1        0.55       Waveform tie Normal/SVEB; summary below rescue threshold.
case_f17030           0                0          2              2             0        0.55              Waveform tie Normal/VEB 0.50; summary insufficient
case_f18383           1                0          1              1             0        0.55               waveform weak tie, summary below rescue threshold
case_f20245           3                3          0              0             0        0.55               waveform vote tied; nearest neighbors lean Fusion
```
total mismatches: 32