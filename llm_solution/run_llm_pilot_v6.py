#!/usr/bin/env python
"""
Prompt-v6 dual-retrieval LLM ECG pilot runner (waveform-authoritative rule).
Preserves results/ .. results_v5/ and writes only to results_v6/.
Model restricted to opencode-go/deepseek-v4.1-flash.

Usage:
  python run_llm_pilot_v6.py --dry-run
  python run_llm_pilot_v6.py --resume --workers 3 --timeout 900
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_llm_pilot as rp  # reuse call_opencode / parse_json_predictions

RES = HERE / "results_v6"
RAW = RES / "raw"
BATCHES = RES / "batches"
MODEL = "opencode-go/deepseek-v4.1-flash"
MAX_PROMPT = 40000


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


def format_ref(ref, mean_profiles):
    names = {0: "0 Normal/AAMI-N", 1: "1 SVEB/AAMI-S", 2: "2 VEB/AAMI-V", 3: "3 Fusion/AAMI-F"}
    lines = [
        "Training-set reference ranges from a random sample of 4,000 training beats/class (actual SVEB 2,223 and Fusion 641) - 25th / 50th / 75th percentiles (classes overlap strongly; soft context only, NOT cutoffs):"
    ]
    for c in range(4):
        r = ref[str(c)]
        q = lambda k: "/".join(f"{x:g}" for x in r[k])
        lines.append(
            f"- {names[c]}: energy={q('energy')}, amplitude_sum={q('area')}, samples_above50={q('above50')}, samples_above80={q('above80')}, argmax={q('argmax')}, threshold_sign_changes={q('zero_cross')}, max_after_peak={q('later_peak_val')}"
        )
    lines.append("")
    lines.append("Per-class mean condensed_profile_25 from training (average shape only; within-class variance is large - use as a rough morphology reference, not a template):")
    for c in range(4):
        lines.append(f"- class {c}: [" + ", ".join(f"{x:.2f}" for x in mean_profiles[str(c)]) + "]")
    return "\n".join(lines)


def build_prompt_v6(batch_cases, fewshot, ref, mean_profiles):
    rubric = """You are an expert cardiologist/ECG annotator. Classify single-lead ECG heartbeat segments into four AAMI-style diagnostic groups. Use ONLY this message; do NOT call tools, read files, or browse.

EVALUATION PRIOR: this benchmark set is CLASS-BALANCED (~25% per class, 40 cases/class); all four classes are equally important (macro-F1). This is not natural clinical prevalence - do not default to Normal because of natural prevalence. Class 4 (Q: unknown/paced) is excluded from this task.

AAMI class definitions (scientifically important - the groups are heterogeneous):
- 0 = AAMI N group: normal sinus beats PLUS bundle-branch-block (LBBB/RBBB) beats and atrial/junctional escape beats. It INCLUDES narrow typical Normal beats, wide/high-energy BBB beats, low-amplitude noisy multi-peaked variants, and moderate/high-energy multi-peaked Normal beats whose energy/above50 overlaps SVEB. Do NOT label VEB or SVEB merely because QRS is wide, energy is high, or multiple peaks are present.
- 1 = AAMI S group (SVEB): atrial premature, aberrant atrial premature, junctional premature, and supraventricular premature beats. SVEB is heterogeneous: it can be low- or high-energy, narrow or wide/aberrated. Subtle SVEB can closely resemble Normal; wide/high-energy aberrated SVEB can mimic VEB. Use full morphology and the retrieval evidence, not energy alone.
- 2 = AAMI V group (VEB): premature ventricular contractions and ventricular escape beats. Typically wide/bizarre QRS, large abnormal early deflection/plateau, abnormal repolarization, high energy/amplitude_sum. However class-0 BBB beats can also look wide/high-energy. The global peak often sits at/near sample 0, so contiguous_width50 can be small for some VEBs; a VEB may also show an early sharp peak plus a distinct later wave without being Fusion. Use total samples_at_or_above_50%/80%_of_peak, energy/amplitude_sum, segment pattern, exemplars and retrieval together.
- 3 = AAMI F group (Fusion): fusion of a ventricular ectopic and a normal beat - genuine hybrid morphology combining broad/abnormal ventricular-like and normal-like components. Fusion is heterogeneous: it can be the classic low-energy early-peak+later-peak pattern OR a higher-energy broad multi-component mixture with a later dominant peak. Do NOT call Fusion merely because two peaks or a later wave are present; ordinary Normal/SVEB/VEB beats often have later waves. Avoid overcalling Fusion without clear hybrid evidence.

Signal/feature definitions (precise):
- Each beat = 187 normalized samples in [0,1], segmented around the heartbeat; the dominant peak may be near sample 0 OR later; tails are often zero-padded.
- amplitude: max (value @ sample index of global peak), min, mean, std; sum_of_squares_energy = sum(x^2); amplitude_sum = sum(x) (not a clinical area).
- width: samples_at_or_above_50%_of_peak = total count of samples >= 50% of global max; samples_at_or_above_80%_of_peak = total count >=80% of max; contiguous_width50/80 = contiguous samples around the global peak above threshold (truncated at sample 0/186, so can underestimate broad waves at the boundary).
- peaks(idx:amplitude) = up to 4 tallest local maxima (prominence >=0.08, min distance 4 samples); max_sample_after_(global_peak_index+8) = maximum value after 8 samples past the global peak (not necessarily a true second QRS).
- segment_means / segment_maxima = 7 consecutive bins: 0-20, 21-45, 46-70, 71-95, 96-120, 121-150, 151-186.
- slopes: max_up & max_down of first difference; sign_changes_across_0.1_threshold = count of crossings of level 0.1 (not zero-crossings of the raw waveform).
- energy_share: fraction of total sum-of-squares energy in early (0-45), middle (46-120), late (121-186).
- condensed_profile_25: 25 amplitude samples equally spaced at indices 0..186 - coarse shape profile; all classes vary widely.

TWO TRAINING-RETRIEVAL CHANNELS (training data only, NO test labels):
Each blind case ends with two retrieval lines:
  waveform_retrieval: nearest3=[Class(d=...), ...]; knn11_weighted_votes: Normal=..., SVEB=..., VEB=..., Fusion=...
  summary_retrieval: nearest3=[Class(d=...), ...]; knn11_weighted_votes: Normal=..., SVEB=..., VEB=..., Fusion=...
- waveform_retrieval: 11 nearest training beats by cosine distance on the normalized raw 187-sample waveform. This is the PRIMARY channel: it captures detailed shape and is usually the most accurate. Distances are cosine distances (0 = same shape direction; small values like 0.01 mean extremely close waveform shape). nearest3 lists the 3 closest training beats; the vote fractions are distance-weighted (1/d) among the 11 nearest.
- summary_retrieval: 11 nearest training beats by Euclidean distance on 10 standardized scalar features (sum_of_squares_energy, amplitude_sum, width50, above50, above80, threshold_sign_changes, max_after_peak, early/mid/late energy shares). This is an INDEPENDENT SECOND OPINION based on scalar morphology/energy.

How to combine them (IMPORTANT - follow this deterministic evidence rule):
1. Find wave_top = class with the highest waveform_retrieval vote; wave_max = that highest vote; wave_margin = highest minus second-highest waveform vote.
2. Find sum_top = class with the highest summary_retrieval vote; sum_max = that highest summary vote.
3. DEFAULT decision = wave_top. Waveform retrieval is authoritative; use wave_top even when summary disagrees, UNLESS the ONE exception below applies.
4. ONLY EXCEPTION (summary rescue): if wave_max < 0.60 AND wave_margin < 0.25 AND sum_max >= 0.90, then decision = sum_top. This is the ONLY condition under which you may depart from wave_top.
5. Do NOT override wave_top based on personal morphology reasoning, exemplars, or the class definitions. The labeled exemplars and reference tables are supporting context and may be cited in the reason, but they are NOT a license to override the rule. Wide AAMI-N/VEB and Fusion/VEB edge cases are already reflected in the retrieval votes.
6. If both channels agree, the default already equals both top classes.
7. Do not invent retrieval values; use the printed lines exactly.

Decision procedure (concise, per case):
1. Read both retrieval lines: wave_top, wave_max, wave_margin; sum_top, sum_max.
2. Apply steps 3-4 above: predicted_class = wave_top unless the ONE summary-rescue exception is satisfied, in which case predicted_class = sum_top.
3. Confidence: 0.9+ only if both channels agree or wave_max >=0.80; ~0.4-0.6 if waveform is weak/ambiguous. Reason <=15 words, citing waveform/summary retrieval.

Return ONLY valid JSON (no markdown fences, no extra text):
{"predictions":[{"case_id":"case_0001","predicted_class":0,"confidence":0.0,"reason":"short reason <=15 words"}]}
Include EVERY case_id from the batch exactly once (count them before finalizing); predicted_class in {0,1,2,3}; confidence in [0,1].
"""
    ex_lines = []
    for ex in fewshot:
        ex_lines.append(f"LABELED TRAINING EXAMPLE - class {ex['true_class']} ({ex['label']}): {ex['note']}\n{ex['features_text']}")
    prompt = rubric + "\n\n" + format_ref(ref, mean_profiles) + "\n\n" + "\n\n".join(ex_lines)
    prompt += f"\n\nNow classify the following {len(batch_cases)} BLIND cases independently and return ONLY the JSON object:\n\n"
    prompt += "\n\n".join(text for _, text in batch_cases)
    prompt += f"\n\nReturn ONLY JSON now; include all {len(batch_cases)} case_ids exactly once."
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--only-batch", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    RAW.mkdir(parents=True, exist_ok=True)
    BATCHES.mkdir(parents=True, exist_ok=True)
    cases = load_cases()
    fewshot = json.loads((RES / "fewshot_examples.json").read_text(encoding="utf-8"))
    ref = json.loads((RES / "train_reference_ranges.json").read_text(encoding="utf-8"))
    mean_profiles = json.loads((RES / "train_mean_profiles.json").read_text(encoding="utf-8"))
    batches = [cases[i:i + args.batch_size] for i in range(0, len(cases), args.batch_size)]
    p0 = build_prompt_v6(batches[0], fewshot, ref, mean_profiles)
    print(f"[v6] cases={len(cases)} batches={len(batches)} batch_size={args.batch_size} prompt0_chars={len(p0)} model={MODEL}", flush=True)
    if args.dry_run:
        print(p0[:4500])
        print("\n...\n[tail]\n", p0[-1600:])
        return
    if len(p0) > MAX_PROMPT:
        raise SystemExit(f"Prompt too long: {len(p0)} chars")

    indices = list(range(len(batches))) if args.only_batch is None else [args.only_batch]
    todo = [bi for bi in indices if not (args.resume and not args.force and (BATCHES / f"batch_{bi:02d}.json").exists())]

    def process_batch(bi):
        batch = batches[bi]
        prompt = build_prompt_v6(batch, fewshot, ref, mean_profiles)
        if len(prompt) > MAX_PROMPT:
            raise RuntimeError(f"Prompt too long: {len(prompt)}")
        expected = [cid for cid, _ in batch]
        print(f"[v6 batch {bi:02d}] {len(batch)} cases prompt_chars={len(prompt)} -> calling LLM ...", flush=True)
        res = rp.call_opencode(prompt, MODEL, f"llm-ecg-pilot-v6-b{bi:02d}", args.timeout)
        (RAW / f"prompt_batch_{bi:02d}.txt").write_text(prompt, encoding="utf-8")
        (RAW / f"response_batch_{bi:02d}.txt").write_text(res["text"], encoding="utf-8")
        (RAW / f"events_batch_{bi:02d}.json").write_text(json.dumps(res["events"])[:200000], encoding="utf-8")
        try:
            parsed, _ = rp.parse_json_predictions(res["text"], set(expected))
        except Exception as e:
            print(f"  [warn] batch {bi:02d} parse error: {e}; head={res['text'][:250]!r}", flush=True)
            parsed = {}
        missing = [c for c in expected if c not in parsed]
        print(f"[v6 batch {bi:02d}] rc={res['returncode']} time={res['time_sec']:.1f}s tokens={res['tokens']} cost={res['cost']} parsed={len(parsed)}/{len(expected)} missing={missing}", flush=True)
        if not parsed:
            print(f"  [error] batch {bi:02d} failed: {res['stderr_tail'][:300]}", flush=True)
            return bi, None, None
        bout = {"batch_index": bi, "cases": expected, "predictions": parsed, "missing": missing,
                "model": MODEL, "tokens": res["tokens"], "cost": res["cost"],
                "time_sec": res["time_sec"], "sessions": res["sessions"], "prompt_chars": len(prompt)}
        (BATCHES / f"batch_{bi:02d}.json").write_text(json.dumps(bout, indent=2), encoding="utf-8")
        return bi, bout, {k: bout[k] for k in ["batch_index", "model", "tokens", "cost", "time_sec", "sessions", "missing", "prompt_chars"]}

    if todo:
        if args.only_batch is not None or args.workers <= 1:
            for bi in todo:
                _, _, rec = process_batch(bi)
                if rec:
                    with open(RES / "call_log.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
        else:
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(process_batch, bi) for bi in todo]
                for fut in as_completed(futs):
                    _, _, rec = fut.result()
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
                "batches": len(batches), "batch_size": args.batch_size, "prompt_version": "v6"}
        (RES / "run_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
        print("[v6 done] predictions:", summ, flush=True)


if __name__ == "__main__":
    main()
