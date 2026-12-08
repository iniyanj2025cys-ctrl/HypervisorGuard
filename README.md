## HypervisorGuard

HypervisorGuard is a local research prototype for hypervisor telemetry anomaly detection. It pairs a plain HTML/CSS/JavaScript dashboard with a FastAPI backend, SQLite prediction store, and a PyTorch Transformer Encoder Autoencoder. The included telemetry is a generated sample for research demonstrations; results are not evidence of production infrastructure or cyberattack detection performance.

## Included data and schema

`backend/data/hypervisor_telemetry.csv` is the supplied 20,000-row dataset (20 nodes, 14,000 train / 3,000 validation / 3,000 test rows, 1,377 labeled anomaly rows). It contains the 11 numeric telemetry features listed in the UI, plus timestamp, node ID, ground-truth labels, anomaly type, and split. The model uses only numeric telemetry features. Training fits its scaler on normal rows in the train split; the validation split selects the 99th percentile of normal sequence reconstruction error as threshold; test labels are used only for post-detection evaluation.

## Run locally

1. Install Python 3.10–3.12 (64-bit) and make sure `python` and `pip` resolve in your terminal. PyTorch may use CPU; install a CUDA-enabled PyTorch build separately if your machine supports it.
2. In a terminal, change into `HypervisorGuard/backend`.
3. Create an environment and install dependencies:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

4. Start the application from the `backend` directory:

   ```powershell
   uvicorn main:app --reload
   ```

5. Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The frontend is served by FastAPI; do not open the HTML file directly. Chart.js and the Inter font load from public CDNs, so those visuals need network access. API docs are at `/docs`.

## Workflow

1. Start on Dashboard to inspect dataset counts and status.
2. Open Dataset Analysis to review schema, missing values, duplicates, and a CSV preview. Uploading a CSV replaces the active dataset after schema validation.
3. The included Transformer checkpoint, scaler, and test predictions load automatically; no training step is required. Dashboard cards and charts are populated from the stored prediction database. Dataset Analysis displays the pre-trained configuration, loss history summary, validation threshold, feature correlations, and data preview.
4. Detection & Results already shows the held-out **test** predictions. You can run another split if needed. Each result includes per-sequence mean squared reconstruction error, selected threshold, binary prediction, ground-truth label, anomaly type, and split.
5. Model Evaluation already shows the test accuracy, precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, and confusion matrix. Reports & Export provides the saved prediction CSV, event CSV, and evaluation PDF after the first export request.

Training artifacts (`transformer_autoencoder.pt`, `scaler.joblib`, `config.json`, and `history.json`) are saved in `backend/models/`; detection records are persisted in `backend/database/hypervisorguard.sqlite`.

This delivery includes those artifacts already trained on the supplied dataset and the held-out test predictions already stored in SQLite. The packaged checkpoint completed 50 epochs (final train loss 0.00816, validation loss 0.07903). It trained on a deterministic sample of 512 normal training windows, taken at stride four to keep CPU training practical; the scaler was fitted on all normal training rows. The validation threshold is the 99th percentile of normal validation reconstruction errors. These settings and losses are recorded in the model configuration and history files. No extra anomaly examples or predictions were fabricated.

## API overview

| Endpoint | Purpose |
| --- | --- |
| `POST /api/dataset/upload` | Validate and activate a CSV upload |
| `GET /api/dataset/summary`, `/preview` | Dataset counts, quality, and preview |
| `POST /api/model/train` | Start backend Transformer training |
| `GET /api/model/training-status`, `/status` | Actual training and checkpoint status |
| `POST /api/detection/run?split=test` | Score sequences and persist predictions |
| `GET /api/detection/results`, `/api/anomalies` | Predictions and flagged events |
| `GET /api/nodes`, `/api/telemetry` | Node snapshots and time-series data |
| `GET /api/evaluation`, `/api/explainability` | Test metrics and reconstruction details |
| `GET /api/reports/{predictions.csv,events.csv,evaluation.pdf}` | Download generated reports |

## Notes and limitations

- Labels (`is_anomaly`, `anomaly_type`) and `split` are excluded from model features.
- Windows are generated within each node; detection is grouped by node and split. The sample telemetry has limited realism, so scores and metrics are for research demonstration only.
- The dashboard reports reconstruction error, not calibrated probability.
- Use a fresh Python virtual environment when changing dependency versions.
