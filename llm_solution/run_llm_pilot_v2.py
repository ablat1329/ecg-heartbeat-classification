#!/usr/bin/env python
"""
Prompt-v2 LLM ECG pilot runner. Preserves v1 results/ and writes only to results_v2/.
Model restricted to opencode-go/deepseek-v4.1-flash.

Usage:
  python run_llm_pilot_v2.py --dry-run              # check prompt length / contents
  python run_llm_pilot_v2.py --resume --workers 3   # run all batches
  python run_llm_pilot_v2.py --only-batch 0 --resume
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
import run_llm_pilot as rp  # reuse call_opencode / parse_json_predictions

RES = HERE / "results_v2"
RAW = RES / "raw"
BATCHES = RES / "batches"
MODEL = "opencode-go/deepseek-v4.1-flash"


def load_cases():
    txt = (RES / "pilot_cases.txt").read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]
    out = []
    for b in blocks:
        m = re.match(r"CASE\s+(case_\d+)", b)
        if not m:
            raise ValueError(f"bad case block: {b[:80]}")
        out.append((m.group(1), b))
    return out


def format_ref_ranges(ref):
    names = {0: "Normal", 1: "SVEB", 2: "VEB", 3: "Fusion"}
    lines = ["Training-set reference ranges (25th / 50th / 75th percentiles; classes overlap, use as soft context, not cutoffs):"]
    for c in range(4):
        r = ref[str(c)]
        def q(k):
            return "/".join(f"{x:g}" for x in r[k])
        lines.append(
            f"- {names[c]}: energy={q('energy')}, area={q('area')}, above50={q('above50')}, above80={q('above80')}, "
            f"argmax={q('argmax')}, zero_cross={q('zero_cross')}, later_peak={q('later_peak_val')}"
        )
    return "\n".join(lines)


def build_prompt_v2(batch_cases, fewshot, ref):
    rubric = """You are an expert cardiologist and ECG beat annotator. Classify single-lead ECG heartbeat segments into four AAMI-style classes. Use ONLY this message; do NOT call tools, read files, or browse.

IMPORTANT CLASS PRIOR: The evaluation set is CLASS-BALANCED — exactly 40 cases per class (25% each). All four classes are equally important; optimize per-class accuracy/macro-F1, NOT natural prevalence. Do NOT assume Normal is the majority here.

Class definitions:
0 = Normal beat. Usual narrow QRS and P/QRS/T morphology. NORMAL INCLUDES low-amplitude, mildly noisy, multi-peaked Normal variants — do NOT call SVEB/VEB on minor fluctuations, noise, or low energy alone.
1 = Supraventricular ectopic beat (SVEB). Premature beat from above the ventricles; often narrow QRS and can resemble Normal, with subtle abnormal early/mid morphology. SVEB is heterogeneous and can be low- or high-energy; do not equate high energy alone with SVEB. Choose SVEB when morphology differs from Normal beyond ordinary noise, not merely because of rarity.
2 = Ventricular ectopic beat (VEB). Premature ventricular beat: wide/bizarre QRS, large abnormal early deflection/plateau, abnormal repolarization, often high energy/area. CAUTION: in this dataset the global peak often sits at/near sample 0, so contiguous width50 can look small for some VEBs; use total samples_above_50%/80%peak, energy/area, broad elevated segments, and overall abnormal morphology together — a narrow global spike alone does not rule out VEB.
3 = Fusion beat. Hybrid morphology between Normal and VEB; mixed early and mid-beat waveform shape. Fusion is heterogeneous — not only "early peak + later peak"; some are higher-energy mid-beat mixtures, some subtle.

Signal representation: 187 normalized samples [0,1], cut near the R-peak (dominant QRS often in samples 0-20), followed by P/T-wave activity and zero-padded tails. Features: amplitude statistics, samples_above_50%/80%peak (total samples above threshold), contiguous_width50/80 around global peak, local peaks, 7 segment means/maxima, slopes, zero crossings, early(0-45)/middle(46-120)/late(121-186) energy shares, and condensed_profile_25 (25 equally spaced samples 0..186).

Decision process (briefly per case):
- Compare shape evidence against the labeled exemplars but do NOT require exact template matching; each class has diverse variants.
- Prefer VEB for clearly broad/high-energy abnormal complexes; avoid VEB for low-energy narrow noisy beats.
- Distinguish SVEB from Normal using subtle early/mid morphology; distinguish Fusion by mixed/intermediate morphology.
- Use confidence conservatively (0.9+ only when very certain; ~0.5 for borderline).

Return ONLY valid JSON, no markdown fences, no extra text:
{"predictions":[{"case_id":"case_0001","predicted_class":0,"confidence":0.0,"reason":"short reason <=15 words"}]}
Include EVERY case_id from the batch exactly once (check the count before answering). predicted_class in {0,1,2,3}; confidence in [0,1].
"""
    ex_lines = []
    for ex in fewshot:
        ex_lines.append(
            f"LABELED EXAMPLE — class {ex['true_class']} ({ex['label']}): {ex['note']}\n{ex['features_text']}"
        )
    prompt = rubric + "\n\n" + format_ref_ranges(ref) + "\n\n" + "\n\n".join(ex_lines)
    prompt += f"\n\nNow classify the following {len(batch_cases)} blind cases independently and return ONLY the JSON object:\n\n"
    prompt += "\n\n".join(text for _, text in batch_cases)
    prompt += "\n\nReturn ONLY JSON now; include all " + str(len(batch_cases)) + " case_ids exactly once."
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--only-batch", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=360)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    BATCHES.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    fewshot = json.loads((RES / "fewshot_examples.json").read_text(encoding="utf-8"))
    ref = json.loads((RES / "train_reference_ranges.json").read_text(encoding="utf-8"))
    batches = [cases[i:i + args.batch_size] for i in range(0, len(cases), args.batch_size)]
    p0 = build_prompt_v2(batches[0], fewshot, ref)
    print(f"[v2] cases={len(cases)} batches={len(batches)} batch_size={args.batch_size} prompt0_chars={len(p0)} model={MODEL}", flush=True)
    if args.dry_run:
        print(p0[:4000])
        print("...\n[tail]\n", p0[-1200:])
        return
    if len(p0) > 30000:
        raise SystemExit(f"Prompt too long: {len(p0)} chars")

    indices = list(range(len(batches))) if args.only_batch is None else [args.only_batch]
    todo = []
    for bi in indices:
        bf = BATCHES / f"batch_{bi:02d}.json"
        if bf.exists() and args.resume and not args.force:
            continue
        todo.append(bi)

    def process_batch(bi):
        batch = batches[bi]
        prompt = build_prompt_v2(batch, fewshot, ref)
        if len(prompt) > 30000:
            raise RuntimeError(f"Prompt too long: {len(prompt)}")
        expected = [cid for cid, _ in batch]
        print(f"[v2 batch {bi:02d}] {len(batch)} cases prompt_chars={len(prompt)} -> calling LLM ...", flush=True)
        res = rp.call_opencode(prompt, MODEL, f"llm-ecg-pilot-v2-b{bi:02d}", args.timeout)
        (RAW / f"prompt_batch_{bi:02d}.txt").write_text(prompt, encoding="utf-8")
        (RAW / f"response_batch_{bi:02d}.txt").write_text(res["text"], encoding="utf-8")
        (RAW / f"events_batch_{bi:02d}.json").write_text(json.dumps(res["events"])[:200000], encoding="utf-8")
        try:
            parsed, obj = rp.parse_json_predictions(res["text"], set(expected))
        except Exception as e:
            print(f"  [warn] batch {bi:02d} parse error: {e}; head={res['text'][:250]!r}", flush=True)
            parsed = {}
        missing = [c for c in expected if c not in parsed]
        print(f"[v2 batch {bi:02d}] rc={res['returncode']} time={res['time_sec']:.1f}s tokens={res['tokens']} cost={res['cost']} parsed={len(parsed)}/{len(expected)} missing={missing}", flush=True)
        if not parsed:
            print(f"  [error] batch {bi:02d} failed: {res['stderr_tail'][:300]}", flush=True)
            return bi, None, None
        bout = {"batch_index": bi, "cases": expected, "predictions": parsed, "missing": missing,
                "model": MODEL, "tokens": res["tokens"], "cost": res["cost"],
                "time_sec": res["time_sec"], "sessions": res["sessions"], "prompt_chars": len(prompt)}
        bf = BATCHES / f"batch_{bi:02d}.json"
        bf.write_text(json.dumps(bout, indent=2), encoding="utf-8")
        return bi, bout, {k: bout[k] for k in ["batch_index", "model", "tokens", "cost", "time_sec", "sessions", "missing", "prompt_chars"]}

    if todo:
        if args.only_batch is not None or args.workers <= 1:
            results = [process_batch(bi) for bi in todo]
            for bi, bout, rec in results:
                if rec:
                    with open(RES / "call_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(process_batch, bi) for bi in todo]
                for fut in as_completed(futs):
                    bi, bout, rec = fut.result()
                    if rec:
                        with open(RES / "call_log.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(rec) + "\n")

    if args.only_batch is None:
        combined = {}
        tt = {"input": 0, "output": 0, "reasoning": 0}; tc = 0.0; tsec = 0.0
        for bi in range(len(batches)):
            bf = BATCHES / f"batch_{bi:02d}.json"
            if not bf.exists():
                continue
            b = json.loads(bf.read_text(encoding="utf-8"))
            combined.update(b.get("predictions", {}))
            for k in tt:
                tt[k] += int((b.get("tokens") or {}).get(k, 0) or 0)
            tc += float(b.get("cost", 0.0) or 0.0); tsec += float(b.get("time_sec", 0.0) or 0.0)
        rows = []
        for cid, _ in cases:
            p = combined.get(cid)
            rows.append({"case_id": cid, "predicted_class": p["predicted_class"] if p else None,
                         "confidence": p["confidence"] if p else None, "reason": p["reason"] if p else "",
                         "valid": int(p is not None)})
        pd.DataFrame(rows).to_csv(RES / "llm_predictions.csv", index=False)
        summ = {"model": MODEL, "n_cases": len(cases), "n_predicted": sum(r["valid"] for r in rows),
                "total_tokens": tt, "total_cost": tc, "total_llm_time_sec": tsec,
                "batches": len(batches), "batch_size": args.batch_size, "prompt_version": "v2"}
        (RES / "run_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("[v2 done] predictions:", summ, flush=True)


if __name__ == "__main__":
    main()
