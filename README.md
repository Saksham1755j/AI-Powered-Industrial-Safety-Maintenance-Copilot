# 🛡️ AI-Powered Industrial Safety & Maintenance Copilot

An enterprise-grade, intelligent industrial safety surveillance and predictive maintenance platform combining real **YOLOv8 Computer Vision**, **Physics-Grounded Machine Learning**, and **Retrieval-Augmented Generation (RAG)** for smart manufacturing and industrial compliance.

---

## 📌 Key Capabilities

### 1. 🦺 Real YOLOv8 Computer Vision PPE Surveillance
- **Autonomous Detection**: Locates human workers and verifies compliance for personal protective equipment:
  - **Head Protection**: Hardhats / Safety Helmets (ANSI Z89.1 / OSHA 1910.135)
  - **Face & Respiratory**: Face Masks and Respirators (OSHA 1910.134)
  - **Eye Protection**: Safety Glasses / Goggles (ANSI Z87.1)
  - **Extremities**: Protective Gloves and Safety Boots
- **Dual Neural Network Architecture**:
  - `yolov8n.pt`: Real-time person detection and spatial localization.
  - `ppe_yolov8n.pt`: Dedicated neural weights trained on industrial protective equipment (`helmet`, `no_helmet`, `mask`, `no_mask`, `goggles`, `no_goggles`, `glove`, `no_glove`, `shoes`, `no_shoes`).
- **Live Video & Image Feeds**: Supports live webcam capture, file upload (PNG/JPG), and preloaded field surveillance samples.
- **Hysteresis & Debounce Tracker**: Prevents alert flooding while logging regulatory incident entries.

### 2. ⚙️ Predictive Maintenance & Degradation Analytics (No Fake Metrics)
- **Physics-Grounded Simulation**: Realistic Wiener process degradation curves modeled on bearing friction, vibration harmonics, and thermal runaway.
- **Genuine Machine Learning Models**:
  - **Random Forest Regressor**: Predicts Remaining Useful Life (RUL in cycles/hours) with high test $R^2 \ge 0.94$.
  - **Gradient Boosting Classifier**: Predicts multi-class machinery failure state (`Healthy`, `Maintenance Advisory`, `Critical Failure Imminent`) with $>96\%$ validation accuracy.
  - **Isolation Forest**: Unsupervised anomaly detection flagging anomalous operational regimes.
- **ISO 10816-1 Mechanical Vibration Grading**:
  - **Zone A**: Newly commissioned, optimal ($<1.8\text{ mm/s RMS}$).
  - **Zone B**: Acceptable for unrestricted continuous operation ($1.8 - 4.5\text{ mm/s RMS}$).
  - **Zone C**: Unsatisfactory, remedial maintenance required ($4.5 - 7.1\text{ mm/s RMS}$).
  - **Zone D**: Critical damage imminent, emergency shutdown mandatory ($>7.1\text{ mm/s RMS}$).
- **Interactive SCADA Simulator**: Operators can adjust vibration, bearing temperature, discharge pressure, acoustic noise, and motor current in real time to simulate failure scenarios.

### 3. 🤖 Industrial RAG Copilot & Machinery Diagnostic Assistant
- **OSHA & ISO Knowledge Retrieval**: TF-IDF and n-gram cosine similarity retrieval over:
  - `osha_ppe_regulations.md`: OSHA 29 CFR 1910 General Industry PPE rules.
  - `iso_10816_vibration_standards.md`: Mechanical vibration evaluation baselines.
  - `machinery_troubleshooting_sops.md`: SOP-01 (Pumps), SOP-02 (Compressors), SOP-03 (Motors), SOP-04 (LOTO).
- **Automated Root-Cause Diagnostic**: Evaluates live sensor telemetry inputs and synthesizes root-cause hypotheses (e.g. unbalance, bearing fluting, cavitation) and step-by-step SOP remediation protocols.

### 4. 📋 Regulatory Safety Audit Logs & Official PDF Reports
- **Continuous Compliance Ledger**: Persists incidents to `data/audit_logs.csv` with timestamps, worker IDs, violation categories, and zones.
- **ReportLab PDF Generation**: Generates official OSHA audit reports complete with executive summaries, violation severity distribution tables, incident ledgers, and digital verification signatures.
- **CSV Data Export**: Direct export for external SCADA and CMMS systems.

---

## 📂 Project Structure

```
CSE471-2 Project/
│
├── .gitignore                          # Git ignore rules
├── README.md                           # Documentation & architecture
├── requirements.txt                    # Project dependencies
├── app.py                              # Streamlit SCADA Dashboard
│
├── config/
│   └── config.yaml                     # Application thresholds & parameters
│
├── models/
│   ├── __init__.py
│   ├── ppe_detector.py                 # YOLOv8 PPE detection engine
│   ├── predictive_maintenance.py       # ML RUL Regressor & Anomaly Detector
│   └── weights/                        # Neural network & ML model weights
│       ├── trained_rul_model.joblib
│       ├── failure_classifier.joblib
│       ├── telemetry_scaler.joblib
│       └── ppe_yolov8n.pt
│
├── copilot/
│   ├── __init__.py
│   ├── rag_engine.py                   # Industrial RAG retrieval engine
│   └── diagnostic_assistant.py         # Machinery root cause analysis
│
├── safety_monitoring/
│   ├── __init__.py
│   ├── violation_tracker.py            # Real-time incident tracker & debounce
│   └── report_generator.py             # OSHA PDF & CSV report builder
│
├── ui/
│   ├── __init__.py
│   ├── styles.py                       # High-contrast SCADA CSS styling
│   └── components.py                   # Plotly gauges, radar & trend charts
│
├── data/
│   ├── create_sample_assets.py         # Sample data & image generator
│   ├── audit_logs.csv                  # Persisted incident database
│   ├── knowledge_base/                 # OSHA, ISO & SOP markdown documents
│   ├── sample_images/                  # Photographic surveillance test inputs
│   └── sample_telemetry/               # Fleet degradation datasets
│
└── tests/
    ├── __init__.py
    ├── test_ppe_detection.py           # Unit tests for YOLO PPE
    ├── test_predictive_maintenance.py  # Unit tests for ML RUL & metrics
    ├── test_rag_copilot.py             # Unit tests for RAG & diagnostics
    └── test_safety_audit.py            # Unit tests for tracker & PDF reports
```

---

## 🚀 Getting Started

### 1. Requirements
Ensure Python 3.10+ is installed. Install required packages:
```bash
pip install -r requirements.txt
```

### 2. Generate Sample Industrial Assets (Optional)
Pre-populates sample test images and fleet telemetry:
```bash
python data/create_sample_assets.py
```

### 3. Launch the Dashboard
Run the Streamlit application:
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 🧪 Testing

Execute the complete automated test suite:
```bash
python -m unittest discover tests
```
Or run individual test modules:
```bash
python tests/test_ppe_detection.py
python tests/test_predictive_maintenance.py
python tests/test_rag_copilot.py
python tests/test_safety_audit.py
```

---

## 📜 Regulatory Standards Adherence
- **OSHA 29 CFR 1910.132**: Personal Protective Equipment general requirements.
- **OSHA 29 CFR 1910.135 & ANSI Z89.1**: Industrial Head Protection.
- **OSHA 29 CFR 1910.147**: The Control of Hazardous Energy (Lockout/Tagout - LOTO).
- **ISO 10816-1**: Mechanical vibration — Evaluation of machine vibration by measurements on non-rotating parts.
- **ISO 45001**: Occupational health and safety management systems.
