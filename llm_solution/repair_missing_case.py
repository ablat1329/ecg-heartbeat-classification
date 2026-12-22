#!/usr/bin/env python
"""Re-run the LLM only for a case missing from a saved batch, then merge into that batch file."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_llm_pilot as rp

RESULTS = HERE / "results"
pred_path = RESULTS / "llm_predictions.csv"
pred = pd.read_csv(pred_path)
missing = pred[pred["valid"] == 0]["case_id"].tolist()
if not missing:
    print("No missing predictions.")
    raise SystemExit(0)
cases = dict(rp.load_cases())
fewshot = json.loads((RESULTS / "fewshot_examples.json").read_text(encoding="utf-8"))
for cid in missing:
    prompt = rp.build_prompt([(cid, cases[cid])], fewshot)
    print(f"[repair] calling LLM for {cid} (prompt chars {len(prompt)}) ...", flush=True)
    res = rp.call_opencode(prompt, rp.ALLOWED_MODEL, f"llm-ecg-pilot-repair-{cid}", timeout=600)
    (rp.RAW / f"prompt_repair_{cid}.txt").write_text(prompt, encoding="utf-8")
    (rp.RAW / f"response_repair_{cid}.txt").write_text(res["text"], encoding="utf-8")
    parsed, _ = rp.parse_json_predictions(res["text"], {cid})
    print(f"[repair] parsed={parsed} tokens={res['tokens']} cost={res['cost']} time={res['time_sec']:.1f}s", flush=True)
    if cid not in parsed:
        raise SystemExit(f"Repair failed for {cid}: {res['text'][:300]}")
    # merge into the batch file that contains this case
    for bf in sorted((RESULTS / "batches").glob("batch_*.json")):
        b = json.loads(bf.read_text(encoding="utf-8"))
        if cid in b.get("cases", []):
            b["predictions"][cid] = parsed[cid]
            b["missing"] = [c for c in b.get("cases", []) if c not in b["predictions"]]
            b["repair_call"] = {"tokens": res["tokens"], "cost": res["cost"], "time_sec": res["time_sec"]}
            bf.write_text(json.dumps(b, indent=2), encoding="utf-8")
            print(f"[repair] merged {cid} into {bf.name}", flush=True)
            break
    with open(RESULTS / "call_log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"batch_index": "repair_" + cid, "model": rp.ALLOWED_MODEL, "tokens": res["tokens"],
                            "cost": res["cost"], "time_sec": res["time_sec"], "sessions": res["sessions"], "missing": []}) + "\n")
