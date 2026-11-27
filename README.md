# 🛡️ AI-Powered Industrial Safety & Maintenance Copilot

An enterprise-grade, intelligent industrial monitoring and decision-support platform combining **Deep Learning for Computer Vision (CSE471)** and **Deep Learning for Natural Language Processing (CSE472)** to detect workplace safety violations, monitor equipment health, provide explainable AI insights (Grad-CAM), and maintain a continuous regulatory compliance audit trail.

---

## 📌 Project Objectives & Architecture

The system delivers an end-to-end AI monitoring solution for heavy manufacturing facilities:

1. **Qualcomm PPE-Detection with YOLO Person Association**: YOLOv8 detects workers; Qualcomm's ONNX Runtime model provides verified positive `helmet` and `vest` observations. It never treats an absent box as proof that a worker lacks PPE.
2. **Spatial Association Compliance Engine**: Computes spatial bounding box intersections between workers and safety gear to flag missing PPE rather than checking overall image presence.
3. **Automated Incident Severity Grading**: Automatically assigns severity tiers (`CRITICAL`, `HIGH`, `MEDIUM`, `LOW`) based on OSHA 29 CFR 1910 regulations.
4. **MobileNetV2 Equipment Defect Classifier**: PyTorch transfer learning model classifying machinery condition into 4 industrial categories.
5. **Explainable AI (Grad-CAM)**: Generates saliency heatmaps highlighting the exact pixel regions that influenced MobileNetV2 classification decisions.
6. **Video Processing Pipeline**: OpenCV-powered stream extraction with configurable frame subsampling, real-time annotation overlays, and downloadable MP4 output.
7. **NLP Incident Text Classifier**: Machine learning classifier categorizing incident descriptions into 5 regulatory classes with confusion matrix reporting.
8. **Structured Incident Report Generation**: Automated CAPA (Corrective and Preventive Action) reporting grounded in real detections without hallucination.
9. **Conversational RAG Copilot**: Intelligent assistant answering natural language questions about SQLite incident records and OSHA standards, explicitly stating when data is absent.
10. **Persistent SQLite Incident Ledger & Reporting**: Searchable incident database with one-click official PDF (ReportLab) and CSV exports.

---

## 📂 Modular Project Structure

```
CSE471-2 Project/
├── app.py                              # Central 6-Page Streamlit SCADA Dashboard
├── requirements.txt                    # Project dependencies
├── README.md                           # Master technical documentation
├── .env.example                        # Environment variables template
├── .gitignore                          # Git hygiene rules
├── yolov8n.pt                          # Base YOLOv8 object detector weights
│
├── config/
│   ├── __init__.py
│   └── settings.py                     # Global paths, thresholds, and limits
│
├── modules/
│   ├── __init__.py
│   ├── computer_vision/                # CV Module (CSE471)
│   │   ├── __init__.py
│   │   ├── detector.py                 # YOLOv8 person + Qualcomm PPE adapter
│   │   ├── qualcomm_ppe_detector.py    # Cached ONNX Runtime PPE-Detection inference
│   │   ├── ppe_compliance.py           # Spatial association & violation rules
│   │   ├── video_processor.py          # OpenCV video pipeline & MP4 writer
│   │   ├── classifier.py               # MobileNetV2 equipment defect classifier
│   │   └── explainability.py           # Grad-CAM CNN saliency explainer
│   │
│   ├── nlp/                            # NLP Module (CSE472)
│   │   ├── __init__.py
│   │   ├── incident_classifier.py      # Incident text classifier
│   │   ├── report_generator.py         # Grounded CAPA incident reports
│   │   ├── embeddings.py               # Dense vector index & similarity search
│   │   └── chatbot.py                  # RAG conversational assistant over SQLite
│   │
│   ├── database/                       # Database Module
│   │   ├── __init__.py
│   │   ├── models.py                   # Incident dataclass schema
│   │   └── db_manager.py               # SQLite persistence, queries & metrics
│   │
│   └── reporting/                      # Regulatory Reporting Module
│       ├── __init__.py
│       ├── csv_export.py               # Clean CSV ledger export
│       └── pdf_export.py               # ReportLab official PDF audit reports
│
├── training/                           # Model Training & Evaluation
│   ├── __init__.py
│   ├── train_classifier.py             # MobileNetV2 fine-tuning pipeline
│   ├── train_nlp.py                    # Incident text classification pipeline
│   └── evaluate.py                     # Metric calculation & confusion matrices
│
├── utils/                              # Shared Utilities
│   ├── __init__.py
│   ├── helpers.py                      # Image helpers, IoU, UUID generators
│   └── validators.py                   # File format & size security validators
│
├── assets/
│   └── styles.css                      # Industrial Dark Navy SCADA Theme
│
├── data/                               # Assets & Storage
│   ├── incidents.db                    # Persistent SQLite database
│   ├── evidence/                       # Cropped violation evidence snapshots
│   ├── knowledge_base/                 # OSHA 1910, ISO 10816 & Machinery SOPs
│   ├── sample_images/                  # Photographic surveillance test inputs
│   └── sample_videos/                  # Preloaded test surveillance MP4 video
│
├── models/
│   └── weights/                        # Model artifacts
│       ├── ppe_yolov8n.pt              # Neural weights for industrial PPE
│       ├── mobilenet_equipment.pt      # Fine-tuned MobileNetV2 weights
│       ├── incident_classifier.joblib  # Trained NLP vectorizer & classifier
│       └── incident_classifier_meta.joblib
│
└── tests/                              # Automated Unit Test Suites
    ├── __init__.py
    ├── test_computer_vision.py         # CV, spatial association & Grad-CAM tests
    ├── test_nlp.py                     # Incident text classifier, report & RAG tests
    ├── test_database.py                # SQLite persistence, filtering & stats tests
    └── test_reporting.py               # PDF and CSV generator tests
```

---

## 💻 Tech Stack

- **Computer Vision**: OpenCV, Ultralytics YOLOv8, PyTorch, Torchvision MobileNetV2, Grad-CAM.
- **Natural Language Processing**: Hugging Face Transformers, Scikit-Learn TF-IDF, Vector Cosine Similarity Search, Template-Grounded Generative CAPA.
- **Frontend & Visualizations**: Streamlit, Plotly Express & Graph Objects, Custom CSS (Dark Navy Industrial SCADA theme).
- **Database**: SQLite 3 with indexing on timestamps, severity, and category.
- **Reporting**: ReportLab (vector PDF generation) and Pandas (CSV).

## PPE model status and fine-tuning

The primary PPE engine is now **Qualcomm PPE-Detection**, executed locally with
ONNX Runtime float32. Its verified classes are `helmet` and `vest`; YOLOv8n
remains the separate person detector. It has no negative PPE classes, so an
absent helmet/vest detection is manual review rather than a fabricated safety
incident. See [MODEL_CARD.md](MODEL_CARD.md) and [ARCHITECTURE.md](ARCHITECTURE.md)
for the checked tensor contract, class map, licensing, providers, and data flow.

The reproducible real-data fine-tuning workflow, dataset license notes,
hard-negative rules, evaluation gates, and release process are in
[`training/ppe/README.md`](training/ppe/README.md). Use
[`notebooks/ppe_finetune_colab.ipynb`](notebooks/ppe_finetune_colab.ipynb) for
GPU-backed execution. It does not deploy a candidate automatically.

For Qualcomm validation, use `training/validate_qualcomm_ppe.py` with reviewed
ground-truth boxes; use `training/benchmark_ppe_engines.py` for same-image legacy
YOLO vs ONNX CPU timing.

---

## 🚀 Installation & Running

### 1. Requirements Installation
```bash
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
Verify all 21 unit tests across all 4 modules:
```bash
python -m unittest discover tests
```

### 3. Launch the Streamlit SCADA Dashboard
```bash
streamlit run app.py
```
Open **`http://localhost:8501`** in your browser.

---

## 🖥️ 6-Page Dashboard Overview

1. **🏢 Page 1: Overview Dashboard**
   - Live KPI cards: Total processed videos, observed workers, safety violations, critical breaches, and PPE compliance percentage.
   - Interactive Plotly severity donut chart and 14-day daily incident frequency line chart.
   - Live table of recent incidents with status badges.

2. **📹 Page 2: Live & Video Monitoring**
   - **Image Inspection Mode**: Select preloaded field images (`unprotected_pedestrians.jpg`, `field_personnel.jpg`, `factory_floor_multiple_workers.jpg`) or upload custom inspection photos.
   - **Video Pipeline Mode**: Subsample video frames at configurable intervals, run real-time inference, write annotated MP4 output, and download processed video.
   - **Live Camera Input**: Optional webcam snapshot stream.
   - Real-time bounding box annotations with worker status badges, evidence cropping, and automatic SQLite logging.

3. **📋 Page 3: Incident Management**
   - Searchable, multi-filter incident ledger (filter by keyword, severity tier `CRITICAL`, `HIGH`, `MEDIUM`, `LOW`, and category).
   - Detailed incident viewer with captured evidence photo preview.
   - Operational status update (`OPEN`, `UNDER_REVIEW`, `RESOLVED`).
   - One-click CSV and PDF export.

4. **📄 Page 4: AI Reports**
   - Generates structured, regulatory audit reports grounded in detected facts.
   - Formulates specific CAPA (Corrective and Preventive Action) based on ANSI/OSHA standards.
   - Supports both single incident audits and facility period synthesis reports.
   - One-click official PDF download with SHA-256 digital verification hash.

5. **🤖 Page 5: AI Copilot (RAG)**
   - Conversational assistant answering factual queries about stored SQLite records:
     - *"How many helmet violations occurred today?"*
     - *"Which incident had the highest severity?"*
     - *"Show all incidents involving missing safety vests."*
     - *"Summarise the incidents from the last seven days."*
   - Regulatory knowledge retrieval over OSHA 1910 and ISO 10816 standards.
   - Strictly avoids hallucination by citing verified records and explicitly stating when facts are absent.

6. **📊 Page 6: Model Performance & Explainable AI**
   - Genuine, non-fabricated metrics: Confusion matrix, accuracy, and sample breakdown for the NLP classifier.
   - Verified YOLOv8 class mappings and MobileNetV2 architecture details.
   - **Interactive Grad-CAM Sandbox**: Upload any equipment image to compute activation gradients and visualize the saliency heatmap explaining the prediction.

---

## 📜 Regulatory Standards Adherence

- **OSHA 29 CFR 1910.132**: General Personal Protective Equipment requirements.
- **OSHA 29 CFR 1910.135 & ANSI Z89.1**: Industrial Head Protection (Hardhats).
- **ANSI/ISEA 107-2020**: High-Visibility Safety Apparel (Reflective Vests).
- **OSHA 29 CFR 1910.134**: Respiratory Protection Standards (Masks).
- **OSHA 29 CFR 1910.133 & ANSI Z87.1**: Eye and Face Protection.
- **ISO 10816-1**: Mechanical vibration evaluation of industrial machinery.
- **ISO 45001**: Occupational health and safety management systems.
