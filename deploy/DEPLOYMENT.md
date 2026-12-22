# Deployment Guide — ECG Heartbeat Classifier

## 1. Run locally (Streamlit)

```powershell
cd D:\HeartBeat_project\deploy
python -m pip install -r requirements.txt   # streamlit + CPU torch + numpy + pandas
streamlit run app.py
```

Browser opens at `http://localhost:8501`. Tick **Use bundled sample_beats.csv** to see the demo immediately.

CLI inference without Streamlit:

```powershell
python inference.py --input sample_beats.csv --output sample_predictions.csv --report sample_report.txt
```

## 2. Deploy to Hugging Face Spaces (Streamlit SDK)

Files in this folder are already in Space format:
- `README.md` has the required front matter (`sdk: streamlit`, `sdk_version: 1.37.1`, `app_file: app.py`)
- `requirements.txt`, `app.py`, `inference.py`, `models/`, `sample_beats.csv`, `model_architecture.png`

### Option A — CLI upload (fastest)

```powershell
python -m pip install -U "huggingface_hub[cli]"
huggingface-cli login          # paste a token with write access from huggingface.co/settings/tokens

# create a Streamlit Space (visit the printed URL once to accept/confirm if asked)
huggingface-cli repo create ecg-heartbeat-classifier --repo-type space --space_sdk streamlit

cd D:\HeartBeat_project\deploy
huggingface-cli upload your-username/ecg-heartbeat-classifier . . --repo-type space
```

Notes:
- Replace `your-username` with your HF username.
- An existing Space can also be updated with the same `upload` command.
- The Space repo **bundles the two model checkpoints** (356 KB total), so no separate model-repo or token is needed at runtime. Public file URLs are also available at `https://huggingface.co/spaces/<user>/<space>/resolve/main/models/full_os15.pt`.
- Streamlit Spaces use the CPU Basic free tier; the ensemble is tiny (~42k params per model) and inference over thousands of beats is fast.

### Option B — web UI

1. Go to huggingface.co/new-space → choose a name, SDK **Streamlit**, hardware **CPU basic (free)**, public/private as desired.
2. Upload all files from this `deploy` folder (keep `models/` subfolder and `README.md` front matter).
3. The Space builds automatically and serves on `https://huggingface.co/spaces/<user>/ecg-heartbeat-classifier`. Any build/runtime logs appear in the Space's **App** tab.

## 3. Optional: separate model repo + Space

If you want to keep weights in a model repo instead of the Space:

```powershell
huggingface-cli upload your-username/ecg-heartbeat-model .\models --repo-type model
```

Then in a Space, download at startup with `hf_hub_download("<user>/ecg-heartbeat-model", "full_os15.pt")` instead of bundling `models/`. For this small model, bundling is simpler and has no cold-start download.

## 4. Versions / notes

- Local tested: Python 3.12.3, torch 2.9.0+cpu, numpy 1.26.4, pandas 2.2.2, streamlit 1.37.1.
- `requirements.txt` uses the PyTorch CPU wheel index (`--extra-index-url https://download.pytorch.org/whl/cpu`) to avoid installing CUDA libraries in a free CPU Space; it also includes `shap==0.48.0` for the per-beat SHAP explanations.
- SHAP is computed live with `shap.GradientExplainer` on a bundled 80-beat background (`shap_background.npy`); for the 34-beat bundled sample it takes a few seconds. Files up to 100 beats get SHAP for every row; larger files compute SHAP on demand for the selected beat to keep the app responsive.
- The `torch.load` loader first attempts `weights_only=True`, falling back to `weights_only=False` only for these project checkpoints (they contain Python config/metadata).
- The app never writes to the repo; predictions are generated in memory and downloadable as CSV.
- Hugging Face Spaces requires the README front matter at the top of `README.md`; do not remove it.
- No license is declared for this model; add a license and model card details before a public release if needed.
