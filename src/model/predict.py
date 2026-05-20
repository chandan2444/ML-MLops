"""
Inference / Prediction Engine.
Loads preprocessor + model artifacts and makes predictions on new data.
Exposes both single-record and batch prediction APIs.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import joblib
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

_ARTIFACT_DIR = Path("models/artifacts")

# Columns expected by the preprocessor (raw input)
RAW_COLUMNS = [
    "gender", "senior_citizen", "partner", "dependents", "tenure",
    "phone_service", "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support", "streaming_tv",
    "streaming_movies", "contract", "paperless_billing", "payment_method",
    "monthly_charges", "total_charges", "num_support_calls",
]


class ChurnPredictor:
    """
    Singleton-style predictor that loads artifacts once and reuses them.
    Thread-safe for Streamlit's caching pattern.
    """

    _instance: Optional["ChurnPredictor"] = None

    def __init__(self, artifact_dir: Union[str, Path] = _ARTIFACT_DIR):
        self.artifact_dir = Path(artifact_dir)
        self._load_artifacts()

    def _load_artifacts(self):
        preprocessor_path = self.artifact_dir / "preprocessor.pkl"
        model_path = self.artifact_dir / "best_model.pkl"
        meta_path = self.artifact_dir / "training_metadata.json"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run the training pipeline first."
            )

        from src.data.preprocess import ChurnPreprocessor  # avoid circular on import
        self.preprocessor = ChurnPreprocessor.load(self.artifact_dir)
        self.model = joblib.load(model_path)

        self.metadata: Dict[str, Any] = {}
        if meta_path.exists():
            with open(meta_path) as f:
                self.metadata = json.load(f)

        self.model_name = self.metadata.get("best_model_name", "Unknown")
        logger.info(f"Predictor ready | Model: {self.model_name}")

    def predict(self, raw_input: Union[Dict, pd.DataFrame]) -> Dict[str, Any]:
        """
        Predict churn for a single customer (dict) or batch (DataFrame).

        Returns:
        --------
        dict with keys:
          - churn_label     : "Yes" | "No"
          - churn_prob      : float (0-1), probability of churn
          - risk_level      : "Low" | "Medium" | "High" | "Critical"
          - recommendation  : str
          - model_used      : str
        """
        if isinstance(raw_input, dict):
            df = pd.DataFrame([raw_input])
        else:
            df = raw_input.copy()

        # Ensure expected columns present; fill missing with defaults
        for col in RAW_COLUMNS:
            if col not in df.columns:
                df[col] = np.nan

        X = self.preprocessor.transform(df)
        proba = self.model.predict_proba(X)[:, 1]
        preds = (proba >= 0.5).astype(int)

        if len(proba) == 1:
            return self._build_single_result(preds[0], proba[0])

        # Batch result
        return {
            "predictions": [
                self._build_single_result(p, pr) for p, pr in zip(preds, proba)
            ]
        }

    def _build_single_result(self, pred: int, prob: float) -> Dict[str, Any]:
        label = "Yes" if pred == 1 else "No"
        risk, reco = self._risk_and_recommendation(prob)
        return {
            "churn_label": label,
            "churn_prob": round(float(prob), 4),
            "churn_prob_pct": f"{prob * 100:.1f}%",
            "risk_level": risk,
            "recommendation": reco,
            "model_used": self.model_name,
        }

    @staticmethod
    def _risk_and_recommendation(prob: float):
        if prob < 0.30:
            return "Low", "Customer is likely to stay. Maintain standard engagement."
        elif prob < 0.55:
            return "Medium", "Monitor closely. Consider a proactive retention offer."
        elif prob < 0.75:
            return "High", "Urgent: Offer a discount or loyalty plan immediately."
        else:
            return "Critical", "Immediate intervention required. Escalate to retention team."

    @property
    def model_metrics(self) -> Dict[str, Any]:
        return self.metadata.get("metrics", {})

    @property
    def feature_names(self) -> List[str]:
        return self.metadata.get("feature_names", [])
