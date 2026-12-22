#!/usr/bin/env python
"""
Streamlit app serving the ECG heartbeat 4-class deep-learning ensemble.
Deploy on Hugging Face Spaces (sdk: streamlit) or run locally:
  streamlit run app.py
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

_APP_DIR = Path(__file__).resolve().parent
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from inference import (
    CLASS_IDS,
    CLASS_NAMES,
    DEFAULT_MODELS,
    classification_metrics,
    compute_shap_values,
    format_metrics,
    load_bundle,
    load_shap_background,
    predict_probs,
    read_csv_bytes,
)

BASE_DIR = _APP_DIR
SAMPLE_PATH = BASE_DIR / "sample_beats.csv"

st.set_page_config(page_title="ECG Heartbeat Classifier", page_icon="🫀", layout="wide")

MODEL_CHOICES = {
    "Ensemble: full_os10 + full_os15 (recommended)": [DEFAULT_MODELS["full_os10"], DEFAULT_MODELS["full_os15"]],
    "Single model: full_os10": [DEFAULT_MODELS["full_os10"]],
    "Single model: full_os15": [DEFAULT_MODELS["full_os15"]],
}
SHAP_ALL_LIMIT = 100


@st.cache_resource
def get_models(choice: str) -> list:
    return load_bundle(MODEL_CHOICES[choice])


@st.cache_resource
def get_shap_background() -> np.ndarray:
    return load_shap_background()


@st.cache_data(show_spinner="Running ECG classification ...")
def run_predictions(file_bytes: bytes, choice: str) -> dict:
    X, y = read_csv_bytes(file_bytes)
    models = get_models(choice)
    probs = predict_probs(models, X)
    preds = probs.argmax(axis=1)
    df = pd.DataFrame({
        "row": np.arange(len(preds)),
        "predicted_class": preds,
        "predicted_label": [CLASS_NAMES[int(c)] for c in preds],
    })
    result = {"X": X, "y": y, "probs": probs, "preds": preds, "df": df}
    if y is not None:
        df["true_class"] = y
        df["true_label"] = [CLASS_NAMES.get(int(c), f"Excluded/unknown ({int(c)})") for c in y]
        valid = np.isin(y, CLASS_IDS)
        df["correct"] = np.where(valid, (preds == y).astype(int), -1)
        result["valid_mask"] = valid
        if valid.any():
            result["metrics"] = classification_metrics(y[valid], preds[valid])
    for c in CLASS_IDS:
        df[f"prob_class_{c}"] = probs[:, c]
    return result


@st.cache_data(show_spinner="Computing SHAP values for all beats ...")
def run_shap(file_bytes: bytes, choice: str, limit: int) -> np.ndarray:
    X, _ = read_csv_bytes(file_bytes)
    n = min(limit, len(X))
    models = get_models(choice)
    return compute_shap_values(models, X[:n], background=get_shap_background(), nsamples=25, seed=42)


@st.cache_data(show_spinner="Computing SHAP values for the selected beat ...")
def run_shap_single(file_bytes: bytes, choice: str, row: int) -> np.ndarray:
    X, _ = read_csv_bytes(file_bytes)
    models = get_models(choice)
    return compute_shap_values(models, X[row:row + 1], background=get_shap_background(), nsamples=25, seed=42)[0]


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🫀 ECG Heartbeat Classifier")
    model_choice = st.radio("Model", list(MODEL_CHOICES.keys()), index=0)
    st.markdown("---")
    st.subheader("About")
    st.markdown(
        """
**Task:** 4-class heartbeat classification from 187-sample ECG beats.

**Classes:** Normal (0), Supraventricular ectopic (1), Ventricular ectopic (2), Fusion (3).

**Model:** compact 1D CNN ensemble (~42k params per model) trained on the MIT-BIH-derived Kaggle heartbeat dataset with fourth-root class weights and random minority oversampling.

**Test metrics (ensemble):** 98.54% accuracy, **0.9059 macro-F1**, 0.8964 balanced accuracy; VEB recall 96.5%, SVEB recall 79.3%, Fusion recall 83.3%.

⚠️ **Research demo only — not a medical device.** The public dataset split is beat-wise (no patient IDs), so performance is benchmark-specific and likely optimistic for unseen patients.
        """
    )
    st.markdown("---")
    st.subheader("Input format")
    st.markdown(
        "- CSV with **187** columns (ECG samples), or **188** columns where the last column is the class label.\n"
        "- Values are normalized amplitudes `[0, 1]` (same preprocessing as the Kaggle heartbeat dataset).\n"
        "- No header required; a header row is also auto-detected."
    )
    if SAMPLE_PATH.exists():
        st.download_button(
            "⬇️ Download sample CSV",
            SAMPLE_PATH.read_bytes(),
            file_name="sample_beats.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.title("🫀 ECG Heartbeat Classification")
st.caption("Upload a CSV of heartbeat beats (187 samples each) or use the bundled sample file. "
           "Research demonstration only; not for clinical diagnosis.")

uploaded = st.file_uploader("Upload heartbeat CSV", type=["csv"], accept_multiple_files=False)
use_sample = st.checkbox("Use bundled sample_beats.csv", value=False)
file_bytes = None
source_name = None
if uploaded is not None:
    file_bytes = uploaded.getvalue()
    source_name = uploaded.name
elif use_sample and SAMPLE_PATH.exists():
    file_bytes = SAMPLE_PATH.read_bytes()
    source_name = "sample_beats.csv (bundled)"

if file_bytes is None:
    st.info("Upload a CSV in the sidebar/main area, or tick **Use bundled sample_beats.csv** and run the demo.")
    st.markdown(
        """
### Expected CSV
- 187 columns per row = one heartbeat waveform (samples `t0..t186`), optionally an extra 188th column with the true label 0–4.
- The bundled sample contains 34 beats (8 from each of classes 0–3 and 2 from the excluded class 4, which is ignored in metric calculation but still classified into classes 0–3).
- The model output is one probability per class for every row.
        """
    )
    st.stop()

try:
    res = run_predictions(file_bytes, model_choice)
except Exception as e:
    st.error(f"Could not process input: {type(e).__name__}: {e}")
    st.stop()

X = res["X"]
probs = res["probs"]
preds = res["preds"]
df = res["df"]
n_rows = len(preds)

st.success(f"Processed **{source_name}** — {n_rows:,} beats × 187 samples using **{model_choice}**.")

if "metrics" in res:
    valid = res["valid_mask"]
    metrics = res["metrics"]
    st.subheader("Evaluation metrics")
    st.caption(f"Computed on {int(valid.sum()):,} rows whose true label is in {CLASS_IDS} "
               f"({int((~valid).sum()):,} rows with other labels, e.g., class 4 Unknown, are excluded from metrics).")
    m1, m2, m3 = st.columns(3)
    m1.metric("Accuracy", f"{metrics['accuracy']:.2%}")
    m2.metric("Macro F1", f"{metrics['macro_f1']:.4f}")
    m3.metric("Balanced accuracy", f"{metrics['balanced_accuracy']:.4f}")
    with st.expander("Per-class metrics", expanded=True):
        rep_rows = []
        for c in CLASS_IDS:
            mc = metrics["per_class"][str(c)]
            rep_rows.append({
                "class": c,
                "label": CLASS_NAMES[c],
                "precision": round(mc["precision"], 4),
                "recall": round(mc["recall"], 4),
                "f1": round(mc["f1"], 4),
                "support": mc["support"],
            })
        st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)
    with st.expander("Text report"):
        st.code(format_metrics(metrics), language="text")

st.subheader("Predictions")
col_a, col_b = st.columns([1, 1])
with col_a:
    counts = df["predicted_label"].value_counts().rename_axis("Predicted class").reset_index(name="Count")
    st.bar_chart(counts.set_index("Predicted class"))
with col_b:
    display_cols = ["row", "predicted_class", "predicted_label"]
    if "true_label" in df.columns:
        display_cols += ["true_label", "correct"]
    display_cols += [f"prob_class_{c}" for c in CLASS_IDS]
    st.dataframe(df[display_cols].head(200), use_container_width=True, hide_index=True)
    st.caption(f"Showing first {min(200, n_rows):,} of {n_rows:,} rows. Download the full predictions below.")
    st.download_button(
        "⬇️ Download predictions CSV",
        df.to_csv(index=False).encode("utf-8"),
        file_name="ecg_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )

st.subheader("SHAP explanation (per beat)")
st.caption(
    "GradientExplainer (expected gradients on the model logits), averaged over the selected model(s); "
    "background = 80 class-balanced training beats; values are in logit space (positive pushes the output logit up, "
    "negative pushes it down). For files with ≤ 100 beats, every beat is explained below; for larger files, SHAP is "
    "computed on demand for the inspected beat in the next section."
)

shap_values_all = None
if n_rows <= SHAP_ALL_LIMIT:
    try:
        shap_values_all = run_shap(file_bytes, model_choice, n_rows)
    except Exception as e:
        st.warning(f"SHAP computation failed: {type(e).__name__}: {e}")
else:
    st.info(f"This file has {n_rows:,} beats (> {SHAP_ALL_LIMIT}); per-beat SHAP summary is precomputed for files up to "
            f"{SHAP_ALL_LIMIT} rows. Use the single-beat inspector below to compute SHAP for any chosen row.")

if shap_values_all is not None:
    n_shap = len(shap_values_all)
    shap_rows = []
    for i in range(n_shap):
        c = int(preds[i])
        vals = shap_values_all[i, :, c]
        absv = np.abs(vals)
        tot = float(absv.sum()) + 1e-12
        top = int(np.argmax(absv))
        top_val = float(vals[top])
        order = np.argsort(absv)[::-1][:3]
        shap_rows.append({
            "row": i,
            "predicted_class": c,
            "predicted_label": CLASS_NAMES[c],
            "top_shap_index": f"t{top}",
            "top_shap_value": round(top_val, 4),
            "top_shap_direction": "toward predicted" if top_val >= 0 else "against predicted",
            "top3_indices": ", ".join(f"t{int(j)}" for j in order),
            "early_0_45_share": round(float(absv[:46].sum() / tot), 3),
            "middle_46_120_share": round(float(absv[46:121].sum() / tot), 3),
            "late_121_186_share": round(float(absv[121:].sum() / tot), 3),
        })
    shap_df = pd.DataFrame(shap_rows)
    st.markdown(f"**Per-beat SHAP summary** (attribution for each beat's predicted class; {n_shap} beats explained)")
    st.dataframe(shap_df.head(200), use_container_width=True, hide_index=True)
    st.caption("early = indices 0–45, middle = 46–120, late = 121–186. Top value is the signed SHAP value at the single most influential sample index for the predicted class.")

    buf = io.BytesIO()
    payload = {
        "shap_values": shap_values_all.astype(np.float32),           # (n, 187, 4) logit-space SHAP values per beat
        "X_raw": X[:n_shap].astype(np.float32),
        "probs": probs[:n_shap].astype(np.float32),
        "preds": preds[:n_shap].astype(np.int64),
        "classes": np.array(CLASS_IDS, dtype=np.int64),
    }
    if res["y"] is not None:
        payload["y_true"] = res["y"][:n_shap].astype(np.int64)
    np.savez_compressed(buf, **payload)
    st.download_button(
        "⬇️ Download SHAP values for all beats (.npz: shap_values[n,187,4], X_raw, probs, preds, y_true)",
        buf.getvalue(),
        file_name="ecg_shap_values.npz",
        mime="application/octet-stream",
        use_container_width=True,
    )

    chart_shap = pd.DataFrame({
        f"output {c} — {CLASS_NAMES[c]}": np.abs(shap_values_all[:, :, c]).mean(axis=0) for c in CLASS_IDS
    })
    st.markdown("**Mean |SHAP| across ECG sample indices (analyzed beats)**")
    st.line_chart(chart_shap)

st.subheader("Inspect a single beat")
row = st.number_input("Row to inspect", min_value=0, max_value=n_rows - 1, value=0, step=1)
row = int(row)
left, right = st.columns([1.4, 1])
with left:
    st.markdown(f"**ECG waveform — row {row}**")
    st.line_chart(pd.DataFrame({"amplitude": X[row]}))
with right:
    st.markdown(f"**Class probabilities — row {row}**")
    p_df = pd.DataFrame({"probability": probs[row]}, index=[f"{c} {CLASS_NAMES[c]}" for c in CLASS_IDS])
    st.bar_chart(p_df)
    info = f"Predicted: **{int(preds[row])} — {CLASS_NAMES[int(preds[row])]}** (p={probs[row, preds[row]]:.3f})"
    if "true_label" in df.columns:
        info += f"  \nTrue: **{int(df.iloc[row]['true_class'])} — {df.iloc[row]['true_label']}**"
    st.markdown(info)

# ---- per-sample SHAP for the inspected beat (all rows if precomputed, otherwise computed on demand)
sv_row = None
if shap_values_all is not None and row < len(shap_values_all):
    sv_row = shap_values_all[row]
else:
    try:
        sv_row = run_shap_single(file_bytes, model_choice, row)
    except Exception as e:
        st.warning(f"SHAP computation for the selected beat failed: {type(e).__name__}: {e}")

if sv_row is not None:
    pred_cls = int(preds[row])
    st.markdown(f"**SHAP values — row {row}, predicted class {pred_cls} ({CLASS_NAMES[pred_cls]})**")
    shap_vals = sv_row[:, pred_cls]
    sh_left, sh_right = st.columns([1.4, 1])
    with sh_left:
        st.bar_chart(pd.DataFrame({"SHAP value (logit)": shap_vals}))
        st.caption("Bars above zero support the predicted class; bars below zero oppose it. x-axis = ECG sample index 0–186.")
    with sh_right:
        order = np.argsort(np.abs(shap_vals))[::-1][:10]
        top_df = pd.DataFrame({
            "sample_index": [f"t{i}" for i in order],
            "shap_value": [round(float(shap_vals[i]), 4) for i in order],
            "direction": ["toward predicted" if shap_vals[i] > 0 else "against predicted" for i in order],
        })
        st.dataframe(top_df, use_container_width=True, hide_index=True)
    with st.expander("SHAP values for this beat across all 4 output classes (top-8 indices overall)"):
        top_idx = np.argsort(np.abs(sv_row).max(axis=1))[::-1][:8]
        all_cls_df = pd.DataFrame({
            f"C{c} {CLASS_NAMES[c]}": [round(float(sv_row[i, c]), 4) for i in top_idx] for c in CLASS_IDS
        }, index=[f"t{i}" for i in top_idx])
        st.dataframe(all_cls_df, use_container_width=True)
        st.download_button(
            "⬇️ Download SHAP values for this beat (CSV: 187 rows × 4 classes)",
            pd.DataFrame(sv_row, columns=[f"shap_class_{c}" for c in CLASS_IDS]).assign(sample_index=np.arange(187)).set_index("sample_index").to_csv().encode("utf-8"),
            file_name=f"shap_row_{row}.csv",
            mime="text/csv",
            use_container_width=True,
        )

st.divider()
st.caption("Model: 4-class smallcnn ensemble (full_os10 + full_os15). "
           "Full research, training, metrics, SHAP and interpretability documentation are in the main project folder. "
           "This Space is a research demonstration and must not be used for medical decisions.")
