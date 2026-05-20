"""Unit tests for the preprocessing pipeline."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
import pytest
from src.data.preprocess import ChurnPreprocessor


@pytest.fixture
def sample_df():
    """Minimal valid raw dataframe."""
    return pd.DataFrame({
        "customer_id": ["CUST-00001", "CUST-00002"],
        "gender": ["Male", "Female"],
        "senior_citizen": [0, 1],
        "partner": ["Yes", "No"],
        "dependents": ["No", "Yes"],
        "tenure": [12, 36],
        "phone_service": ["Yes", "Yes"],
        "multiple_lines": ["No", "Yes"],
        "internet_service": ["DSL", "Fiber optic"],
        "online_security": ["No", "Yes"],
        "online_backup": ["Yes", "No"],
        "device_protection": ["No", "Yes"],
        "tech_support": ["No", "Yes"],
        "streaming_tv": ["No", "Yes"],
        "streaming_movies": ["No", "Yes"],
        "contract": ["Month-to-month", "One year"],
        "paperless_billing": ["Yes", "No"],
        "payment_method": ["Electronic check", "Mailed check"],
        "monthly_charges": [65.50, 89.99],
        "total_charges": [786.0, 3239.64],
        "num_support_calls": [2, 0],
        "churn": ["Yes", "No"],
    })


class TestChurnPreprocessor:
    def test_fit_transform_returns_correct_shape(self, sample_df):
        pre = ChurnPreprocessor()
        X, y = pre.fit_transform(sample_df)
        assert len(X) == 2
        assert len(y) == 2

    def test_target_binary(self, sample_df):
        pre = ChurnPreprocessor()
        _, y = pre.fit_transform(sample_df)
        assert set(y.unique()).issubset({0, 1})

    def test_transform_drops_customer_id(self, sample_df):
        pre = ChurnPreprocessor()
        X, _ = pre.fit_transform(sample_df)
        assert "customer_id" not in X.columns

    def test_engineer_features_added(self, sample_df):
        pre = ChurnPreprocessor()
        X, _ = pre.fit_transform(sample_df)
        assert "charges_per_month" in X.columns
        assert "is_long_tenure" in X.columns

    def test_transform_unseen_data(self, sample_df):
        pre = ChurnPreprocessor()
        pre.fit_transform(sample_df)
        new = sample_df.copy()
        new["churn"] = ["No", "No"]
        X_new = pre.transform(new)
        assert X_new.shape[1] == len(pre.feature_names)

    def test_missing_values_handled(self, sample_df):
        pre = ChurnPreprocessor()
        sample_df.loc[0, "monthly_charges"] = None
        X, y = pre.fit_transform(sample_df)
        assert not X.isnull().any().any()
