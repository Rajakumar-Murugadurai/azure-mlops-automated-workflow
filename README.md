# 🚀 Azure MLOps Automated Workflow

End-to-end Machine Learning Operations (MLOps) pipeline on **Microsoft Azure ML** with automated data preprocessing, EDA, model training, MLflow experiment tracking, and REST API integration.

---

## 📋 Project Overview

This project implements a **production-grade ML pipeline** for multi-class animal classification using the UCI Zoo dataset. It covers the complete ML lifecycle — from raw data ingestion to model deployment and monitoring via Azure ML REST APIs.

### 🎯 Key Highlights
- ✅ Automated Data Preprocessing & Feature Engineering
- ✅ Comprehensive EDA with Correlation & Feature Importance Analysis
- ✅ Multi-Model Training (Logistic Regression & Random Forest)
- ✅ MLflow Experiment Tracking (Accuracy, Precision, Recall, F1-Score)
- ✅ Azure ML REST API Integration for Pipeline Monitoring
- ✅ Achieved **93.3% accuracy** on multi-class classification

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    AZURE ML WORKSPACE                         │
├─────────────────────────────────────────────────────────────┤
│                                                              │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌─────────┐ │
│  │   Data   │──▶│   EDA    │──▶│   Model  │──▶│  Deploy  │ │
│  │  Ingest  │   │ Analysis │   │ Training │   │   API    │ │
│  └──────────┘   └──────────┘   └──────────┘   └─────────┘ │
│       │               │              │              │        │
│       └───────────────┴──────────────┴──────────────┘        │
│                         MLflow Tracking                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Category | Technologies |
|----------|-------------|
| **Language** | Python 3.10+ |
| **ML Framework** | Scikit-Learn |
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **MLOps** | MLflow, Azure ML Studio |
| **API** | Flask, Azure REST APIs |
| **Cloud** | Microsoft Azure |

---

## 📁 Project Structure

```
azure-mlops-automated-workflow/
├── 01_data_preprocessing.py        # Data cleaning, imputation & normalization
├── 02_exploratory_data_analysis.py # EDA, correlation, feature importance
├── 03_ml_pipeline.py               # Model training & evaluation
├── 04_api_access.py                # Azure ML REST API integration
├── azure_ml_complete_notebook.py   # Complete pipeline with MLflow logging
├── zoo.csv                         # Source dataset (101 animals, 16 features)
├── class.csv                       # Class label mapping (7 animal types)
├── requirements.txt                # Python dependencies
├── .gitignore                      # Git ignore rules
└── README.md                       # Project documentation
```

---

## ⚙️ Setup & Installation

```bash
# Clone the repository
git clone https://github.com/Rajakumar-Murugadurai/azure-mlops-automated-workflow.git
cd azure-mlops-automated-workflow

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

---

## 🚀 Usage

### Run Pipeline Locally (Step by Step)

```bash
# Step 1: Data Preprocessing
python 01_data_preprocessing.py

# Step 2: Exploratory Data Analysis
python 02_exploratory_data_analysis.py

# Step 3: Model Training & Evaluation
python 03_ml_pipeline.py

# Step 4: API Access (requires Azure credentials)
python 04_api_access.py
```

### Run on Azure ML Studio

Upload `azure_ml_complete_notebook.py` to Azure ML Studio and run as a notebook with MLflow tracking enabled.

---

## 📊 Results

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | 86.67% | 0.8512 | 0.8667 | 0.8512 |
| **Random Forest** | **93.33%** | **0.9298** | **0.9333** | **0.9298** |

---

## 📈 Pipeline Activities

| Phase | Activity | Description |
|-------|----------|-------------|
| Data Pipeline | Data Ingestion | Load Zoo & Class datasets |
| Data Pipeline | Preprocessing | Missing value imputation, MinMax normalization |
| Data Pipeline | EDA | Heatmaps, distributions, binning, feature importance |
| Data Pipeline | DataOps | MLflow metric & artifact logging |
| ML Pipeline | Model Selection | Logistic Regression & Random Forest |
| ML Pipeline | Training | 70/30 stratified train-test split |
| ML Pipeline | Evaluation | Accuracy, Precision, Recall, F1-Score |
| ML Pipeline | MLOps Logging | 4+ metrics logged per model in MLflow |
| API Access | REST API | Azure ML workspace & experiment retrieval |

---

## 🔑 Azure Configuration

To use the API access module, update the credentials in `04_api_access.py`:

```python
SUBSCRIPTION_ID = "<your-subscription-id>"
RESOURCE_GROUP = "API"
WORKSPACE_NAME = "APIWorkspace"
BEARER_TOKEN = "<your-azure-bearer-token>"
```

Get your token:
```bash
az account get-access-token --query accessToken -o tsv
```

---

## 📜 License

This project is for educational purposes as part of the CCZG506 coursework.

---

## 🤝 Connect

**Rajakumar Murugadurai**  
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue)](https://www.linkedin.com/in/rajakumar-murugadurai)  
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black)](https://github.com/Rajakumar-Murugadurai)

