# AquaMind AI — Smart Rainwater Harvesting & Dual-Tank Storage Optimizer

Interactive residential web simulation dashboard powered by a pure-Python **Machine Learning Rainfall & Catchment Inflow Forecaster** (L2 Ridge Regression + Gradient-Boosted Decision Stumps) and a **Model Predictive Control (MPC) Dual-Tank Storage Optimizer**.

## Features
- **ML Rainfall & Inflow Forecasting (24h–72h)**: Learns barometric pressure tendency, dew-point spread, humidity, cloud cover, and lagged rainfall to predict hourly rainfall with P10–P90 uncertainty bands and storm risk probabilities.
- **Dual-Tank Hydraulic Model**:
  - **Tank A (Primary Filtered Cistern)**: Receives post-first-flush rainwater for indoor utility supply.
  - **Tank B (Utility & Surge Buffer)**: Handles garden irrigation, Tank A cascade, and proactive pre-storm controlled release to bioswale.
- **First-Flush Diversion**: Automatically diverts initial dust/contaminant-heavy roof runoff after dry spells.
- **AI MPC vs. Naive Baseline**: Side-by-side comparison of overflow reduction, self-sufficiency %, mains savings, and interactive digital twin playback.

## Run Locally
```powershell
cd C:\Users\acer\.gemini\antigravity\scratch\smart-rainwater-optimizer
python server.py
```
Then open `http://127.0.0.1:8765` in your browser.

## Run Tests
```powershell
cd C:\Users\acer\.gemini\antigravity\scratch\smart-rainwater-optimizer
python -m pytest -v
```
