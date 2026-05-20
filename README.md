# ChurnShield 🛡️ — End-to-End Customer Churn Predictor

> **A production-grade MLOps project** demonstrating the full ML lifecycle: data engineering, imbalanced classification, hyperparameter tuning, experiment tracking, and deployment.

---

## 🏗️ Architecture

```
ml+mlops/
├── src/
│   ├── data/
│   │   ├── generate_data.py     # Synthetic dataset generator (5,000 records)
│   │   └── preprocess.py        # Preprocessing pipeline + SMOTE balancing
│   └── model/
│       ├── train.py             # XGBoost + RF training with RandomizedSearchCV
│       ├── evaluate.py          # Evaluation charts (ROC, CM, PR, Feature Importance)
│       └── predict.py           # Inference engine with risk classification
├── tests/
│   ├── test_preprocess.py
│   └── test_predict.py
├── data/
│   ├── raw/                     # Generated raw CSV
│   └── processed/               # Train/test splits (post-SMOTE)
├── models/artifacts/            # Saved model + preprocessor + metadata
├── reports/charts/              # Evaluation charts (PNG)
├── mlruns/                      # MLflow experiment tracking
├── app.py                       # Streamlit dashboard (3-page app)
├── pipeline.py                  # Master orchestrator
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline (data → train → evaluate)
```bash
python pipeline.py --stage all
```
Or run individual stages:
```bash
python pipeline.py --stage data        # Generate dataset
python pipeline.py --stage preprocess  # Clean + SMOTE
python pipeline.py --stage train       # Tune & train models
python pipeline.py --stage evaluate    # Generate charts
```

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```

### 4. View MLflow experiment tracking
```bash
mlflow ui --port 5000
```

---

## 🐳 Docker Deployment

```bash
# Build and run all services (app + MLflow server)
docker-compose up --build

# Access:
# Streamlit app  → http://localhost:8501
# MLflow UI      → http://localhost:5000
```

---

## 🧪 Run Tests
```bash
pytest tests/ -v
```

---

## 📊 Key Technical Highlights

| Area | Implementation |
|------|----------------|
| **Imbalanced Data** | SMOTE oversampling (imblearn) |
| **Models** | XGBoost, Random Forest with `RandomizedSearchCV` |
| **CV Strategy** | `StratifiedKFold` (5-fold) |
| **Scoring** | ROC-AUC as primary metric |
| **Tracking** | MLflow (params, metrics, model artifacts) |
| **Preprocessing** | Custom `ChurnPreprocessor` class (fit/transform API) |
| **Feature Engineering** | `charges_per_month`, `is_long_tenure`, `high_monthly_charges` |
| **Deployment** | Streamlit + Docker + Docker Compose |

---

## 🎯 Interview Talking Points

- **Why SMOTE?** The dataset has ~26% churn rate. SMOTE synthesizes minority-class samples to prevent the model from learning a trivial "always predict no-churn" baseline.
- **Why ROC-AUC?** It's threshold-agnostic — critical in churn where the business may want to tune the recall/precision tradeoff differently for different campaigns.
- **Data Leakage Prevention:** The `ChurnPreprocessor` is fit *only* on training data, then applied to test — no leakage from `StandardScaler` or `LabelEncoder`.
- **MLflow:** Every training run is logged with params, metrics, and model artifact — enabling full reproducibility and A/B comparison.
