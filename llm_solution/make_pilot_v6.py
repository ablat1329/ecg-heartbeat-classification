#!/usr/bin/env python
"""
Build prompt-v6 artifacts in results_v6/ WITHOUT touching results/ .. results_v5/.
v6 reuses v5's identical dual-retrieval case text and training exemplars; only the
prompt decision rule changes (waveform retrieval authoritative, one strict exception).
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
V5 = HERE / "results_v5"
V6 = HERE / "results_v6"

FILES = [
    "ground_truth.csv", "pilot_cases.txt", "retrieval_hints.csv",
    "train_reference_ranges.json", "train_mean_profiles.json", "fewshot_examples.json",
]


def main():
    V6.mkdir(parents=True, exist_ok=True)
    for f in FILES:
        shutil.copy2(V5 / f, V6 / f)
    manifest = json.loads((V5 / "pilot_manifest.json").read_text(encoding="utf-8"))
    manifest["prompt_version"] = "v6"
    manifest["note"] = ("Identical blind cases/retrieval/exemplars as v5; v6 prompt makes waveform_retrieval "
                        "authoritative and allows summary override only when waveform max<0.60, margin<0.25, summary max>=0.90.")
    (V6 / "pilot_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("saved v6 dataset ->", V6)


if __name__ == "__main__":
    main()
