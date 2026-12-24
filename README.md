# Car Maintenance Predictor

A Streamlit and machine-learning application for tracking vehicles, service history, fuel logs, and maintenance predictions.

> The application currently uses synthetic demonstration data. Predictions are illustrative and should not be treated as professional mechanical advice.

## Features

- Dashboard with vehicle overview and maintenance alerts
- Vehicle details and service history
- Maintenance prediction using a Random Forest classifier
- Add vehicle and service records
- In-memory session data for interactive demonstrations

## Run locally

Requires Python 3.12 or newer. The pinned deployment dependencies support Python 3.14.

```bash
git clone https://github.com/Naveen022004/Car-Maintenance-Tracker.git
cd Car-Maintenance-Tracker
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source .venv/bin/activate
```

Install and launch:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Open [Streamlit Community Cloud](https://share.streamlit.io/).
2. Select this repository and branch `main`.
3. Set the main file path to `app.py`.
4. Deploy or reboot the existing app after dependency changes.

Choose Python 3.14 in Streamlit Cloud's deployment settings if that option is available. The `runtime.txt` file does not override the Python version selected by Streamlit Community Cloud.

## Project files

- `app.py` — Streamlit interface, session state, and cached predictor setup.
- `model.py` — synthetic data generation, preprocessing, model training, and prediction logic.
- `requirements.txt` — pinned deployment dependencies.
- `runtime.txt` — runtime hint for hosting platforms that support it.

The predictor is cached between Streamlit reruns. The initial synthetic dataset is generated once and reused for both model training and the initial UI session to avoid duplicate startup work.
