#!/usr/bin/env python
"""
Actual LLM run of the v6 waveform-authoritative rule over the full 4-class test set.
Uses a compact version of the v6 rule prompt (no static exemplars/reference tables) so
~20-22 cases fit per Windows command line; every case is still sent to the LLM.

Model: opencode-go/deepseek-v4.1-flash only.

Usage:
  python run_fulltest_llm.py --data-dir results_v6 --out-dir results_v6_compact_check --workers 6
  python run_fulltest_llm.py --data-dir results_fulltest_v6_llm --out-dir results_fulltest_v6_llm --workers 6
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_llm_pilot as rp  # call_opencode + parser

MODEL = "opencode-go/deepseek-v4.1-flash"
MAX_PROMPT_CHARS = 31300  # safe margin below Windows 32,767 command-line limit

BASE_PROMPT = """You are an ECG beat annotator. Follow the deterministic evidence rule EXACTLY. Use ONLY this message; do NOT call tools, read files, or browse.

Classes:
0 = Normal/AAMI-N (normal sinus, bundle-branch block, escape beats; includes wide/high-energy and low-energy variants)
1 = SVEB/AAMI-S (atrial/junctional/supraventricular premature; narrow or wide/aberrated)
2 = VEB/AAMI-V (premature ventricular / ventricular escape; wide/bizarre, high energy)
3 = Fusion/AAMI-F (fusion of ventricular and normal beat)

This is the full natural-distribution test set (~89% Normal, 2.7% SVEB, 7.1% VEB, 0.8% Fusion), NOT a balanced set.

Each case contains a 187-sample feature summary followed by TWO training-only retrieval lines:
  waveform_retrieval: nearest3=[Class(d=...), ...]; knn11_weighted_votes: Normal=..., SVEB=..., VEB=..., Fusion=...
  summary_retrieval: nearest3=[Class(d=...), ...]; knn11_weighted_votes: Normal=..., SVEB=..., VEB=..., Fusion=...
waveform_retrieval = 11 nearest training beats by cosine distance on the raw normalized 187-sample waveform (PRIMARY).
summary_retrieval = 11 nearest training beats by Euclidean distance on 10 standardized scalar features (SECONDARY).
nearest3 lists the 3 closest training beats; knn11_weighted_votes are distance-weighted class fractions (sum ~1.00).

DECISION RULE (deterministic - follow exactly):
1. wave_top = class with highest waveform_retrieval vote; wave_max = that highest waveform vote; wave_margin = highest minus second-highest waveform vote.
2. sum_top = class with highest summary_retrieval vote; sum_max = that highest summary vote.
3. predicted_class = wave_top by default.
4. ONLY EXCEPTION (summary rescue): if wave_max < 0.60 AND wave_margin < 0.25 AND sum_max >= 0.90, then predicted_class = sum_top.
5. Do NOT override otherwise. Ignore morphology, exemplars, and class priors for the class decision; the decision is fully determined by steps 3-4.
6. confidence: use 0.90-0.99 if both channels agree or wave_max >= 0.80; use 0.50-0.70 if waveform is weak/ambiguous. reason <= 12 words, citing waveform/summary retrieval.

Return ONLY valid JSON (no markdown fences, no extra text):
{"predictions":[{"case_id":"case_f00000","predicted_class":0,"confidence":0.0,"reason":"short reason"}]}
Include EVERY case_id from the batch exactly once (count them before finalizing); predicted_class in {0,1,2,3}; confidence in [0,1].

CASES:
"""


def load_cases(data_dir: Path):
    txt = (data_dir / "pilot_cases.txt").read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]
    out = []
    for b in blocks:
        m = re.match(r"CASE\s+(case_\w+)", b)
        if not m:
            raise ValueError(f"bad case block: {b[:100]}")
        out.append((m.group(1), b))
    return out


def build_prompt(batch):
    return BASE_PROMPT + "\n\n".join(text for _, text in batch) + "\n\nReturn ONLY JSON now; include all " + str(len(batch)) + " case_ids exactly once."


def pack_batches(cases, max_chars):
    base_len = len(BASE_PROMPT) + 120
    batches, cur, cur_len = [], [], base_len
    for cid, text in cases:
        add = len(text) + 2
        if cur and cur_len + add > max_chars:
            batches.append(cur); cur, cur_len = [], base_len
        cur.append((cid, text)); cur_len += add
    if cur:
        batches.append(cur)
    return batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=MAX_PROMPT_CHARS)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_dir = HERE / args.data_dir
    out_dir = HERE / args.out_dir
    raw_dir = out_dir / "raw"; batches_dir = out_dir / "batches"
    raw_dir.mkdir(parents=True, exist_ok=True); batches_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(data_dir)
    batches = pack_batches(cases, args.max_chars)
    sizes = [len(b) for b in batches]
    plens = [len(build_prompt(b)) for b in batches[:50]]
    print(f"[compact] cases={len(cases)} batches={len(batches)} cases/batch min={min(sizes)} max={max(sizes)} "
          f"prompt_chars(first50) max={max(plens)} model={MODEL}", flush=True)
    if args.dry_run:
        p = build_prompt(batches[0])
        print(p[:2500]); print("\n...\n", p[-800:]); return
    if max(len(build_prompt(b)) for b in batches) > 32000:
        raise SystemExit("prompt exceeds safe command-line limit")

    def call_batch(bi, batch):
        prompt = build_prompt(batch)
        expected = [cid for cid, _ in batch]
        res = rp.call_opencode(prompt, MODEL, f"llm-ecg-fulltest-v6-b{bi:04d}", args.timeout)
        (raw_dir / f"prompt_batch_{bi:04d}.txt").write_text(prompt, encoding="utf-8")
        (raw_dir / f"response_batch_{bi:04d}.txt").write_text(res["text"], encoding="utf-8")
        (raw_dir / f"tokens_batch_{bi:04d}.json").write_text(json.dumps({"tokens": res["tokens"], "cost": res["cost"], "time_sec": res["time_sec"], "returncode": res["returncode"]}), encoding="utf-8")
        try:
            parsed, _ = rp.parse_json_predictions(res["text"], set(expected))
        except Exception:
            parsed = {}
        missing = [c for c in expected if c not in parsed]
        return parsed, missing, res, len(prompt)

    def process_batch(bi):
        batch = batches[bi]
        bf = batches_dir / f"batch_{bi:04d}.json"
        if bf.exists():
            b = json.loads(bf.read_text(encoding="utf-8"))
            return bi, b.get("predictions", {}), b.get("tokens", {}), b.get("time_sec", 0.0), b.get("prompt_chars", 0)
        expected = [cid for cid, _ in batch]
        all_pred = {}; tokens = {"input": 0, "output": 0, "reasoning": 0}; cost = 0.0; tsec = 0.0; plen = 0
        for attempt in range(2):
            parsed, missing, res, plen = call_batch(bi, batch)
            all_pred.update(parsed)
            for k in tokens:
                tokens[k] += int((res["tokens"] or {}).get(k, 0) or 0)
            cost += float(res["cost"] or 0.0); tsec += float(res["time_sec"] or 0.0)
            if all(c in all_pred for c in expected):
                break
        missing = [c for c in expected if c not in all_pred]
        bout = {"batch_index": bi, "cases": expected, "predictions": all_pred, "missing": missing,
                "tokens": tokens, "cost": cost, "time_sec": round(tsec, 2), "prompt_chars": plen}
        bf.write_text(json.dumps(bout), encoding="utf-8")
        return bi, all_pred, tokens, tsec, plen

    todo = [bi for bi in range(len(batches)) if not (batches_dir / f"batch_{bi:04d}.json").exists()]
    print(f"[compact] todo batches={len(todo)}/{len(batches)}", flush=True)
    done = 0; t_start = time.time(); total_missing = 0
    if todo:
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(process_batch, bi) for bi in todo]
            for fut in as_completed(futs):
                bi, pred, tok, tsec, plen = fut.result()
                b = json.loads((batches_dir / f"batch_{bi:04d}.json").read_text(encoding="utf-8"))
                total_missing += len(b.get("missing", []))
                done += 1
                if done % 25 == 0 or done == len(todo):
                    elapsed = time.time() - t_start
                    print(f"[compact] {done}/{len(todo)} batches done | elapsed {elapsed:.0f}s | eta {elapsed/done*(len(todo)-done):.0f}s | missing_total_so_far={total_missing}", flush=True)

    # combined predictions from batch files + repair files
    combined = {}; tt = {"input": 0, "output": 0, "reasoning": 0}; tc = 0.0; tsec_total = 0.0
    for f in sorted(batches_dir.glob("batch_*.json")) + sorted(batches_dir.glob("repair_*.json")):
        b = json.loads(f.read_text(encoding="utf-8"))
        combined.update(b.get("predictions", {}))
        tk = b.get("tokens") or {}
        for k in tt:
            tt[k] += int(tk.get(k, 0) or 0)
        tc += float(b.get("cost", 0.0) or 0.0); tsec_total += float(b.get("time_sec", 0.0) or 0.0)

    missing_cases = [(cid, text) for cid, text in cases if cid not in combined]
    print(f"[compact] combined={len(combined)}/{len(cases)} missing={len(missing_cases)}", flush=True)
    # repair missing cases in small chunks
    for ri in range(0, len(missing_cases), 5):
        chunk = missing_cases[ri:ri + 5]
        expected = [c for c, _ in chunk]
        for attempt in range(3):
            prompt = build_prompt(chunk)
            res = rp.call_opencode(prompt, MODEL, f"llm-ecg-fulltest-v6-repair{ri//5:04d}", 300)
            try:
                parsed, _ = rp.parse_json_predictions(res["text"], set(expected))
            except Exception:
                parsed = {}
            if parsed:
                combined.update(parsed)
            if all(c in combined for c in expected):
                break
        rfile = batches_dir / f"repair_{ri//5:04d}.json"
        rfile.write_text(json.dumps({"cases": expected, "predictions": parsed, "tokens": res["tokens"], "cost": res["cost"], "time_sec": res["time_sec"]}), encoding="utf-8")
        for k in tt:
            tt[k] += int((res["tokens"] or {}).get(k, 0) or 0)
        tc += float(res["cost"] or 0.0); tsec_total += float(res["time_sec"] or 0.0)
        print(f"[repair] chunk {ri//5} got {len(parsed)}/{len(chunk)}", flush=True)

    rows = []
    for cid, _ in cases:
        p = combined.get(cid)
        rows.append({"case_id": cid, "predicted_class": int(p["predicted_class"]) if p else None,
                     "confidence": p["confidence"] if p else None, "reason": p["reason"] if p else "", "valid": int(p is not None)})
    pd.DataFrame(rows).to_csv(out_dir / "llm_predictions.csv", index=False)
    summ = {"model": MODEL, "n_cases": len(cases), "n_predicted": sum(r["valid"] for r in rows),
            "total_tokens": tt, "total_cost": tc, "total_llm_time_sec": round(tsec_total, 1),
            "batches": len(batches), "workers": args.workers, "prompt": "compact v6 deterministic rule"}
    (out_dir / "run_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("[compact done]", summ, flush=True)


if __name__ == "__main__":
    main()
