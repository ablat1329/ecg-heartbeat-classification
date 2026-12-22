#!/usr/bin/env python
"""
Run the blind LLM ECG classification pilot using OpenCode Go DeepSeek model
(opencode-go/deepseek-v4.1-flash) through the installed OpenCode CLI.

Reads results/pilot_cases.txt + results/fewshot_examples.json.
Sends batches of cases (labels hidden) to the LLM, parses strict JSON predictions,
saves per-batch outputs and combined results/llm_predictions.csv.

Usage:
  python run_llm_pilot.py --only-batch 0          # test one batch
  python run_llm_pilot.py --resume                # run remaining batches
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
RAW = RESULTS / "raw"
BATCHES = RESULTS / "batches"
CALL_CWD = HERE / "_call_cwd"   # empty working dir for CLI invocations

# Resolve the CLI from $OPENCODE_EXE or PATH (no machine-specific absolute path).
OPENCODE_EXE = Path(os.environ["OPENCODE_EXE"]) if os.environ.get("OPENCODE_EXE") else Path(shutil.which("opencode") or "opencode")
ALLOWED_MODEL = "opencode-go/deepseek-v4.1-flash"
CLASS_NAMES = {0: "Normal", 1: "Supraventricular ectopic (SVEB)", 2: "Ventricular ectopic (VEB)", 3: "Fusion"}


def load_cases():
    txt = (RESULTS / "pilot_cases.txt").read_text(encoding="utf-8")
    blocks = [b.strip() for b in re.split(r"\n\s*\n", txt) if b.strip()]
    cases = []
    for b in blocks:
        m = re.match(r"CASE\s+(case_\d+)", b)
        if not m:
            raise ValueError(f"Unparseable case block: {b[:60]}")
        cases.append((m.group(1), b))
    return cases


def build_prompt(batch_cases, fewshot):
    rubric = """You are an expert cardiologist and ECG beat annotator. Classify single-lead ECG heartbeat segments into four AAMI-style classes. Use ONLY the information given in this message. Do NOT call tools, do NOT read files, do NOT browse. These are de-identified benchmark waveform feature summaries.

Class labels:
0 = Normal beat. Narrow QRS complex around the R-peak, usual P/QRS/T morphology; majority class.
1 = Supraventricular ectopic beat (SVEB). Premature beat from above the ventricles; QRS often narrow and can look similar to Normal, with subtle early/mid morphology differences; rare and heterogeneous.
2 = Ventricular ectopic beat (VEB). Premature ventricular beat: wide/bizarre QRS, often larger width_at_50%/80% and large early amplitude/slope, abnormal repolarization; usually distinct from Normal.
3 = Fusion beat. Hybrid morphology between a Normal and a Ventricular ectopic beat; mixed early and mid-beat waveform shape; very rare.

How the signal is represented: each beat has 187 normalized amplitude samples in [0,1]. Segments were cut around the heartbeat near the R-peak (typically early samples 0-20 contain the dominant QRS peak), followed by P/T-wave activity and often zero-padded tails. Features summarize amplitude, QRS-like width around the peak, local peaks, segment means/maxima (7 consecutive segments), slopes, zero crossings, energy shares (early 0-45, middle 46-120, late 121-186), and a 20-point condensed waveform profile (equally spaced samples 0..186).

Useful reasoning hints (not absolute rules):
- Wide QRS-like width and large/broad early deflection with little normal-looking later wave activity -> more likely VEB (2).
- Nearly normal-looking narrow beat but small shape/timing deviations in early/mid segments -> could be SVEB (1) or Normal (0); SVEB is rare, so only choose 1 when evidence genuinely favors it over Normal.
- Mixed features: early QRS not clearly normal but also not a full wide VEB, with distinct mid-beat components -> consider Fusion (3).

You will see labeled few-shot examples from the training set, then a batch of blind cases. Classify every case independently.

Return ONLY valid JSON, no markdown code fences, no extra text, using exactly this schema:
{"predictions":[{"case_id":"case_0001","predicted_class":0,"confidence":0.0,"reason":"short reason"}]}
- predicted_class must be 0, 1, 2, or 3.
- confidence between 0 and 1.
- reason max 15 words.
- Include every case_id from the batch exactly once.
"""
    ex_lines = []
    for ex in fewshot:
        ex_lines.append(f"LABELED EXAMPLE — true class = {ex['true_class']} ({ex['label']}):\n{ex['features_text']}")
    prompt = rubric + "\n\n" + "\n\n".join(ex_lines)
    prompt += "\n\nNow classify the following blind cases and return ONLY the JSON object:\n\n"
    prompt += "\n\n".join(text for _, text in batch_cases)
    prompt += "\n\nReturn ONLY JSON now."
    return prompt


def parse_json_predictions(text, expected_ids):
    """Extract JSON object from model text and validate predictions."""
    text = text.strip()
    # strip markdown fences if any
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
    except Exception:
        # find outermost object
        a = text.find("{"); b = text.rfind("}")
        if a < 0 or b <= a:
            raise ValueError("No JSON object found in output")
        obj = json.loads(text[a:b + 1])
    preds = obj.get("predictions", obj if isinstance(obj, list) else [])
    out = {}
    for p in preds:
        cid = str(p.get("case_id", ""))
        try:
            cls = int(p.get("predicted_class"))
            conf = float(p.get("confidence", 0.0))
        except Exception:
            continue
        if cid in expected_ids and cls in (0, 1, 2, 3):
            out[cid] = {"predicted_class": cls, "confidence": conf, "reason": str(p.get("reason", ""))[:120]}
    return out, obj


def call_opencode(prompt: str, model: str, title: str, timeout: int = 300):
    CALL_CWD.mkdir(parents=True, exist_ok=True)
    cmd = [str(OPENCODE_EXE), "run", "--model", model, "--format", "json", "--title", title, prompt]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(CALL_CWD), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    dt = time.time() - t0
    events = []
    texts = []
    tokens = {"input": 0, "output": 0, "reasoning": 0}
    cost = 0.0
    session_ids = set()
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        events.append(ev)
        if ev.get("sessionID"):
            session_ids.add(ev["sessionID"])
        if ev.get("type") == "text" and isinstance(ev.get("part"), dict):
            texts.append(ev["part"].get("text", ""))
        if ev.get("type") == "step_finish" and isinstance(ev.get("part"), dict):
            tok = ev["part"].get("tokens") or {}
            tokens["input"] += int(tok.get("input", 0) or 0)
            tokens["output"] += int(tok.get("output", 0) or 0)
            tokens["reasoning"] += int(tok.get("reasoning", 0) or 0)
            cost += float(ev["part"].get("cost", 0.0) or 0.0)
    return {
        "text": "".join(texts), "events": events, "returncode": proc.returncode,
        "stderr_tail": proc.stderr[-1500:], "stdout_tail": proc.stdout[-1000:],
        "time_sec": dt, "tokens": tokens, "cost": cost, "sessions": sorted(session_ids),
        "command_model": model,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=ALLOWED_MODEL)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--only-batch", type=int, default=None, help="run only this 0-based batch index (for testing)")
    ap.add_argument("--resume", action="store_true", help="skip batches already saved under results/batches")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=3, help="parallel CLI calls for remaining batches")
    ap.add_argument("--timeout", type=int, default=360)
    args = ap.parse_args()
    if args.model != ALLOWED_MODEL:
        raise SystemExit(f"Model restricted to {ALLOWED_MODEL} by user instruction; got {args.model}")

    RAW.mkdir(parents=True, exist_ok=True); BATCHES.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    fewshot = json.loads((RESULTS / "fewshot_examples.json").read_text(encoding="utf-8"))
    batches = [cases[i:i + args.batch_size] for i in range(0, len(cases), args.batch_size)]
    print(f"[info] cases={len(cases)} batches={len(batches)} batch_size={args.batch_size} model={args.model}", flush=True)

    indices = list(range(len(batches))) if args.only_batch is None else [args.only_batch]
    call_log = []
    all_preds = {}
    todo = []
    for bi in indices:
        batch_file = BATCHES / f"batch_{bi:02d}.json"
        if batch_file.exists() and args.resume and not args.force:
            saved = json.loads(batch_file.read_text(encoding="utf-8"))
            all_preds.update(saved.get("predictions", {}))
            print(f"[batch {bi:02d}] cached ({len(saved.get('predictions', {}))} preds)", flush=True)
            continue
        todo.append(bi)

    def process_batch(bi):
        batch = batches[bi]
        batch_file = BATCHES / f"batch_{bi:02d}.json"
        prompt = build_prompt(batch, fewshot)
        if len(prompt) > 30000:
            raise RuntimeError(f"Prompt too long for Windows command line: {len(prompt)} chars; reduce batch size")
        expected = [cid for cid, _ in batch]
        print(f"[batch {bi:02d}] {len(batch)} cases, prompt_chars={len(prompt)} -> calling LLM ...", flush=True)
        res = call_opencode(prompt, args.model, f"llm-ecg-pilot-b{bi:02d}", args.timeout)
        (RAW / f"prompt_batch_{bi:02d}.txt").write_text(prompt, encoding="utf-8")
        (RAW / f"response_batch_{bi:02d}.txt").write_text(res["text"], encoding="utf-8")
        (RAW / f"events_batch_{bi:02d}.json").write_text(json.dumps(res["events"])[:200000], encoding="utf-8")
        try:
            parsed, obj = parse_json_predictions(res["text"], set(expected))
        except Exception as e:
            parsed = {}
            print(f"  [warn] batch {bi:02d} parse error: {e}; text head: {res['text'][:300]!r}", flush=True)
        missing = [c for c in expected if c not in parsed]
        print(f"[batch {bi:02d}] returncode={res['returncode']} time={res['time_sec']:.1f}s tokens={res['tokens']} cost={res['cost']} parsed={len(parsed)}/{len(expected)} missing={len(missing)}", flush=True)
        if not parsed:
            print(f"  [error] batch {bi:02d} failed; stderr={res['stderr_tail'][:300]}", flush=True)
            return bi, None, None
        batch_out = {
            "batch_index": bi, "cases": expected, "predictions": parsed, "missing": missing,
            "model": args.model, "tokens": res["tokens"], "cost": res["cost"],
            "time_sec": res["time_sec"], "sessions": res["sessions"],
        }
        batch_file.write_text(json.dumps(batch_out, indent=2), encoding="utf-8")
        return bi, batch_out, {k: batch_out[k] for k in ["batch_index", "model", "tokens", "cost", "time_sec", "sessions", "missing"]}

    workers = 1 if args.only_batch is not None else max(1, args.workers)
    if todo and workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(process_batch, bi) for bi in todo]
            for fut in as_completed(futs):
                bi, batch_out, logrec = fut.result()
                if batch_out:
                    all_preds.update(batch_out["predictions"])
                if logrec:
                    call_log.append(logrec)
                    with open(RESULTS / "call_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(logrec) + "\n")
    else:
        for bi in todo:
            bi, batch_out, logrec = process_batch(bi)
            if batch_out:
                all_preds.update(batch_out["predictions"])
            if logrec:
                call_log.append(logrec)
                with open(RESULTS / "call_log.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(logrec) + "\n")

    # combine all batch files if running full/resume or only-batch
    if args.only_batch is None:
        combined = {}
        total_tokens = {"input": 0, "output": 0, "reasoning": 0}; total_cost = 0.0; total_time = 0.0
        for bi in range(len(batches)):
            bf = BATCHES / f"batch_{bi:02d}.json"
            if not bf.exists():
                continue
            b = json.loads(bf.read_text(encoding="utf-8"))
            combined.update(b.get("predictions", {}))
            for k in total_tokens:
                total_tokens[k] += int((b.get("tokens") or {}).get(k, 0) or 0)
            total_cost += float(b.get("cost", 0.0) or 0.0)
            total_time += float(b.get("time_sec", 0.0) or 0.0)
        rows = []
        for cid, _ in cases:
            p = combined.get(cid)
            rows.append({
                "case_id": cid,
                "predicted_class": p["predicted_class"] if p else None,
                "confidence": p["confidence"] if p else None,
                "reason": p["reason"] if p else "",
                "valid": int(p is not None),
            })
        pd.DataFrame(rows).to_csv(RESULTS / "llm_predictions.csv", index=False)
        summary = {
            "model": args.model, "n_cases": len(cases), "n_predicted": sum(1 for r in rows if r["valid"]),
            "total_tokens": total_tokens, "total_cost": total_cost, "total_llm_time_sec": total_time,
            "batches": len(batches), "batch_size": args.batch_size,
        }
        (RESULTS / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("[done] combined predictions:", summary, flush=True)
    else:
        print(f"[done] only-batch {args.only_batch} complete", flush=True)


if __name__ == "__main__":
    main()
