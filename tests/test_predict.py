"""Unit tests for the prediction engine."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest


SAMPLE_CUSTOMER = {
    "gender": "Male", "senior_citizen": 0, "partner": "Yes",
    "dependents": "No", "tenure": 6, "phone_service": "Yes",
    "multiple_lines": "No", "internet_service": "Fiber optic",
    "online_security": "No", "online_backup": "No",
    "device_protection": "No", "tech_support": "No",
    "streaming_tv": "No", "streaming_movies": "No",
    "contract": "Month-to-month", "paperless_billing": "Yes",
    "payment_method": "Electronic check",
    "monthly_charges": 89.5, "total_charges": 537.0,
    "num_support_calls": 3,
}


@pytest.mark.skipif(
    not (Path("models/artifacts") / "best_model.pkl").exists(),
    reason="No trained model found — run pipeline first."
)
class TestChurnPredictor:
    def setup_method(self):
        from src.model.predict import ChurnPredictor
        self.predictor = ChurnPredictor()

    def test_predict_returns_expected_keys(self):
        result = self.predictor.predict(SAMPLE_CUSTOMER)
        assert "churn_label" in result
        assert "churn_prob" in result
        assert "risk_level" in result
        assert "recommendation" in result

    def test_churn_label_valid(self):
        result = self.predictor.predict(SAMPLE_CUSTOMER)
        assert result["churn_label"] in ("Yes", "No")

    def test_churn_prob_range(self):
        result = self.predictor.predict(SAMPLE_CUSTOMER)
        assert 0.0 <= result["churn_prob"] <= 1.0

    def test_risk_level_valid(self):
        result = self.predictor.predict(SAMPLE_CUSTOMER)
        assert result["risk_level"] in ("Low", "Medium", "High", "Critical")
