"""Summarize solution_outputs/runs/*/metrics.json into a compact table.
Usage: python summarize_solution_runs.py
"""
import json
from pathlib import Path

root = Path(r"D:\HeartBeat_project\solution_outputs\runs")
rows = []
for d in sorted(root.iterdir()):
    mf = d / "metrics.json"
    if not mf.exists():
        continue
    try:
        m = json.loads(mf.read_text(encoding="utf-8"))
    except Exception:
        continue
    for split in ("val", "test"):
        if split not in m:
            continue
        s = m[split]
        pc = s["per_class"]
        rows.append({
            "tag": d.name, "split": split, "best_ep": m.get("best_epoch"),
            "acc": s["accuracy"], "bal_acc": s["balanced_accuracy"], "macroF1": s["macro_f1"],
            "weightedF1": s["weighted_f1"], "auc": s.get("macro_ovr_auc"),
            "rec1": pc["1"]["recall"], "f1_1": pc["1"]["f1"],
            "rec2": pc["2"]["recall"], "f1_2": pc["2"]["f1"],
            "rec3": pc["3"]["recall"], "f1_3": pc["3"]["f1"],
            "minRec": s["minority_macro_recall"],
        })
if not rows:
    print("no metrics found")
else:
    hdr = f"{'tag':28} {'split':5} {'ep':>3} {'acc':>6} {'bal':>6} {'macroF1':>7} {'wF1':>6} {'auc':>6} {'r1':>5} {'f1_1':>5} {'r2':>5} {'f1_2':>5} {'r3':>5} {'f1_3':>5} {'minR':>5}"
    print(hdr); print("-"*len(hdr))
    for r in rows:
        auc = f"{r['auc']:.3f}" if r['auc'] is not None else "  -  "
        print(f"{r['tag']:28} {r['split']:5} {str(r['best_ep']):>3} {r['acc']:6.3f} {r['bal_acc']:6.3f} {r['macroF1']:7.4f} {r['weightedF1']:6.3f} {auc:>6} {r['rec1']:5.2f} {r['f1_1']:5.2f} {r['rec2']:5.2f} {r['f1_2']:5.2f} {r['rec3']:5.2f} {r['f1_3']:5.2f} {r['minRec']:5.2f}")
