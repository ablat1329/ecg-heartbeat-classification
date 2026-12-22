# Data

The raw CSV files are **not committed** to this repository because of size
(`mitbih_train.csv` is ~392 MB; `mitbih_test.csv` is ~98 MB) and because they
come from external sources. Download them and place them in this folder.

## Files expected here

| File | Rows | Columns | Notes |
|---|---:|---|---|
| `mitbih_train.csv` | 87,554 | 187 waveform samples + label | Kaggle MIT-BIH heartbeat train CSV (class 0–4) |
| `mitbih_test.csv` | 21,892 | 187 waveform samples + label | Kaggle MIT-BIH heartbeat test CSV (class 0–4) |
| `ptbdb_normal.csv` | 4,046 | 187 samples + label | PTB Diagnostic ECG; EDA only in original code |
| `ptbdb_abnormal.csv` | 10,506 | 187 samples + label | PTB Diagnostic ECG; EDA only in original code |

The MIT-BIH CSVs are headerless: 187 normalized amplitude samples per beat and
one integer label (`0` Normal, `1` SVEB, `2` VEB, `3` Fusion, `4` Q/unknown).
There are no patient/record IDs in these CSVs.

## Source

- Kaggle: `shayanfazeli/heartbeat` — MIT-BIH Arrhythmia Database-derived
  187-sample heartbeat CSVs (125 Hz resampled representation; Kachuee et al.,
  2018, arXiv:1805.00794).
- Mirror/benchmark copy: Zenodo record `16921246` (`mitbih_train.csv`,
  `mitbih_test.csv`; checksums matched the local files).

Expected MD5 checksums for the MIT-BIH CSVs (from our local verification):

```text
7c3ef5146d05335606917778cc899b83  mitbih_train.csv
40a06a9d63289349aa2d9f8dfa41d3da  mitbih_test.csv
```

## Counts

| Split | Normal | SVEB | VEB | Fusion | Q | Total 5-class | 4-class total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 72,471 | 2,223 | 5,788 | 641 | 6,431 | 87,554 | 81,123 |
| Test | 18,118 | 556 | 1,448 | 162 | 1,608 | 21,892 | 20,284 |
| Total | 90,589 | 2,779 | 7,236 | 803 | 8,039 | 109,446 | 101,407 |

`deploy/sample_beats.csv` contains 34 small demo beats and is committed so the
Streamlit demo works without downloading the full data.

## Dataset licensing / attribution

Please check the original dataset and PhysioNet/MIT-BIH terms before
redistributing raw data. This repository links to the sources instead of
re-hosting the full CSVs.
