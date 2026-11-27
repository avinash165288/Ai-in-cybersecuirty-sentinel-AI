# SENTINEL AI
### Intelligent Insider Threat Detection and Behavioural Risk Analysis System

**SENTINEL AI** is an end-to-end AI-powered cybersecurity capstone application built in Python to detect anomalous and potentially malicious insider activities inside an organization across login patterns, file access, removable media usage, working hours, email activity, and data transfers.

> [!IMPORTANT]
> **Data Integrity & Academic Honesty Policy**
> - When the official **CERT Insider Threat Dataset** is placed in `data/raw/`, SENTINEL AI ingests and processes a configurable subset using real ground-truth labels (`answers/insiders.csv`).
> - When CERT files are unavailable locally, SENTINEL AI generates a **clearly labelled synthetic demonstration dataset** (`is_synthetic_demo = True`) and displays explicit demonstration banners across CLI reports and the SOC dashboard. Synthetic demonstration metrics are never presented as real-world experimental benchmarks.

---

## System Architecture

```mermaid
flowchart TD
    A["Data Sources<br/>(CERT Dataset / CSV Upload / Synthetic Demo)"] --> B["Phase 1: Ingestion & Schema Validation<br/>(src/data_loader.py)"]
    B --> C["Phase 2: Preprocessing & EDA<br/>(src/preprocessing.py)<br/>Time-Aware Train / Val / Test Split"]
    C --> D["Phase 3: Feature Selection<br/>(src/feature_selection.py)<br/>Information Gain + RFE"]
    D --> E1["Phase 4: Rule-Based Engine<br/>(src/rule_engine.py)"]
    D --> E2["Phase 5: Supervised ML<br/>(src/ml_models.py)<br/>RF, XGBoost, SVM"]
    D --> E3["Phase 6: Deep Learning & Anomaly<br/>(src/dl_models.py, anomaly_detection.py)<br/>ANN, LSTM, Autoencoder"]
    E1 --> F["Phase 8: Calibrated Risk Scoring (0-100)<br/>(src/risk_scoring.py)"]
    E2 --> F
    E3 --> F
    E2 --> G["Phase 7: Explainable AI<br/>(src/explainability.py)<br/>SHAP Global + LIME Local"]
    E3 --> G
    F --> H["Phase 9: Streamlit SOC Dashboard<br/>(app.py + pages/)"]
    G --> H
    H --> I["Phase 10: Evaluation & Reports<br/>(outputs/)"]
```

---

## Project Structure

```text
sentinel_ai/
├── app.py                     # Main Streamlit SOC Dashboard entrypoint
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation & setup guide
├── .streamlit/config.toml       # Dark navy/black SOC theme configuration
├── data/
│   ├── raw/                   # Place CERT Insider Threat Dataset files here
│   ├── processed/             # Prepared datasets, splits, metrics & metadata JSON
│   └── sample/                # Sample CSVs for testing dashboard uploads
├── models/                    # Saved RF, XGBoost, SVM, ANN, LSTM, Autoencoder & scalers
├── notebooks/                 # Exploratory analysis notebooks
├── outputs/
│   ├── plots/                 # Saved EDA, ROC, Confusion Matrix & SHAP plots
│   └── reports/               # Exported security investigation reports
├── pages/                     # Streamlit dashboard pages (Pages 1–6)
│   ├── dashboard.py           # Page 1: SOC Overview Dashboard
│   ├── employee_analysis.py   # Page 2: Employee Behaviour Analysis
│   ├── threat_detection.py    # Page 3: Threat Detection & CSV Upload
│   ├── model_performance.py   # Page 4: AI Model Performance Comparison
│   ├── explainable_ai.py      # Page 5: Explainable AI (SHAP & LIME)
│   └── reports.py             # Page 6: Security Reports & CSV Exports
├── scripts/
│   ├── prepare_dataset.py     # Phase 1 CLI for CERT inspection & dataset prep
│   └── train_pipeline.py      # Phases 2–8 CLI for full training, XAI & scoring
├── src/                       # Modular Python backend
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_selection.py
│   ├── rule_engine.py
│   ├── ml_models.py
│   ├── dl_models.py
│   ├── anomaly_detection.py
│   ├── explainability.py
│   ├── risk_scoring.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── ui_theme.py
│   └── data_access_ui.py
└── tests/                     # Automated unit & integration tests
```

---

## Dataset Setup (CERT Insider Threat Dataset)

1. Download a release of the **CERT Insider Threat Dataset** (`r4.2` or `r5.2`) from CMU SEI:
   - `https://kilthub.cmu.edu/articles/dataset/Insider_Threat_Test_Dataset/12841247`
2. Place `logon.csv`, `device.csv`, `file.csv`, optional `http.csv` / `email.csv` / `LDAP/`, and `answers/insiders.csv` into `data/raw/`.
3. Run ingestion:
   ```bash
   python scripts/prepare_dataset.py --mode cert --max-employees 200
   ```
   Or run `--mode auto` to use CERT when present and fall back to the clearly labelled synthetic demonstration dataset otherwise.

---

## Quick Start & Execution

Using the project virtual environment (`.venv`, Python 3.11):

1. **Prepare Dataset (Phase 1):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\prepare_dataset.py --mode auto
   ```
2. **Train All Models, Run XAI & Risk Scoring (Phases 2–8):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\train_pipeline.py
   ```
3. **Run Automated Test Suite:**
   ```powershell
   .\.venv\Scripts\python.exe -m pytest tests\ -v
   ```
4. **Launch the Enterprise SOC Dashboard (Phase 9):**
   ```powershell
   .\.venv\Scripts\python.exe -m streamlit run app.py
   ```

---

## Implementation Status

All 10 phases are implemented and verified:
- **Phase 1:** Project setup, architecture, CERT ingestion & synthetic demo generator
- **Phase 2:** Data cleaning, EDA plots, class imbalance & correlation analysis, leakage-free temporal/grouped split
- **Phase 3:** Domain behavioural feature engineering + Information Gain & RFE feature selection
- **Phase 4:** Deterministic SOC rule-based detection engine
- **Phase 5:** Tuned Random Forest, XGBoost, and calibrated SVM classifiers
- **Phase 6:** TensorFlow/Keras ANN, causal-sequence LSTM, and normal-trained Autoencoder anomaly detector
- **Phase 7:** Global & local SHAP + local LIME natural-language alert explanations
- **Phase 8:** Composite 0–100 Risk Scoring Engine separating calibrated probabilities from anomaly scores
- **Phase 9:** 6-page dark-theme Enterprise SOC Streamlit dashboard
- **Phase 10:** End-to-end automated testing, plotting, and documentation
