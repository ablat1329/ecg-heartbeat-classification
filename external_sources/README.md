# External Sources — Downloaded Papers, Code & Data

All materials here were downloaded for audit/reproduction checks and are kept separate from the main project code/data. Originals are untouched.

| Folder | Contents | Source / License |
|---|---|---|
| `peerj_cs4139/` | `PythonSourceCode.py`, `Readme.md`, `SMOKE_TEST_NOTES.md`, `smoke_test/`, `smoke_run/` | PeerJ CS 4139 (Li et al., 2026), supplemental files, article CC-BY 4.0; code/README from https://doi.org/10.7717/peerj-cs.4139/supp-2 / supp-1 |
| `zenodo_16921246/` | `database.zip` (MD5 matches record), `extracted/mitbih_train.csv`, `extracted/mitbih_test.csv` | Zenodo dataset 16921246, CC-BY-ND-4.0; byte-identical to `data\mitbih_train.csv` / `data\mitbih_test.csv` |
| `applsci_2026/` | `applsci_repro.py` (independent reconstruction), `README.md`, `runs/smoke/`, `mitdb_beats_180.npz` | Paper: Elgazzar (2026), Applied Sciences 16(11):5321, https://doi.org/10.3390/app16115321. Official code **not released**; reconstruction from paper text/Table 3 |
| `physionet_mitdb_1.0.0_full/` | `mitdb.zip` + `extracted/mit-bih-arrhythmia-database-1.0.0/` (48 MIT-BIH records, annotations, signals) | PhysioNet MIT-BIH Arrhythmia Database v1.0.0, https://physionet.org/content/mitdb/1.0.0/ |
| `physionet_mitdb_1.0.0/` | Partial direct-download attempt (93.8 MB; some `.atr` failed with HTTP 502) — retained only as record of initial download; use `_full` instead | PhysioNet |

## Compliance verification performed

- **Data identity (Kaggle ↔ Zenodo ↔ PeerJ):** Zenodo archive MD5 `56f9d252dc40c90c12aa027bd23ab4e4` matches the published record checksum; extracted `mitbih_train.csv`/`mitbih_test.csv` MD5s match our `data/` files exactly.
- **PeerJ code smoke test:** executed end-to-end on a reduced CPU subset (2,500 train / 600 test, 2 epochs, 5 folds) in ~56 s without errors; outputs reproduced in `peerj_cs4139/smoke_run/results/`.
- **Applied Sciences reconstruction:** architecture matches Table 3 exactly (398,469 params, all shapes); raw PhysioNet preprocessing reconstructs exactly **109,117** valid beats and the **74,199 / 13,094 / 21,824** split matching the paper's test size; smoke run completed on CPU.
- **No official code exists for the Applied Sciences paper** per its Data Availability Statement and web search; results from it use a different raw-data preprocessing than the Kaggle CSV benchmark, so direct metric comparison has caveats.

See `docs\EXTERNAL_REVIEW.md` for the full cross-paper comparison and 5-class apples-to-apples results.
