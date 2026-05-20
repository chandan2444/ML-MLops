"""
Data Preprocessing Pipeline.
Handles missing values, encoding, feature engineering, and SMOTE for class imbalance.
"""

import logging
from pathlib import Path
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─── Constants ────────────────────────────────────────────────────────────────
CATEGORICAL_BINARY = [
    "gender", "partner", "dependents", "phone_service",
    "paperless_billing",
]
CATEGORICAL_MULTI = [
    "multiple_lines", "internet_service", "online_security",
    "online_backup", "device_protection", "tech_support",
    "streaming_tv", "streaming_movies", "contract", "payment_method",
]
NUMERICAL = ["tenure", "monthly_charges", "total_charges", "num_support_calls"]
TARGET = "churn"
DROP_COLS = ["customer_id"]


class ChurnPreprocessor:
    """
    End-to-end preprocessing pipeline for churn data.
    Fit on training data, transform on train/test/inference.
    """

    def __init__(self):
        self.label_encoders: dict[str, LabelEncoder] = {}
        self.scaler = StandardScaler()
        self.feature_names: list[str] = []
        self._fitted = False

    # ── Private helpers ───────────────────────────────────────────────────────

    def _drop_unusable(self, df: pd.DataFrame) -> pd.DataFrame:
        cols_to_drop = [c for c in DROP_COLS if c in df.columns]
        return df.drop(columns=cols_to_drop)

    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fill numerical NaNs with median, categorical with mode."""
        for col in NUMERICAL:
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(df[col].median())
        for col in CATEGORICAL_BINARY + CATEGORICAL_MULTI:
            if col in df.columns and df[col].isna().any():
                df[col] = df[col].fillna(df[col].mode()[0])
        return df

    def _encode_categorical(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        """Label-encode all categorical columns."""
        all_cat = CATEGORICAL_BINARY + CATEGORICAL_MULTI
        for col in all_cat:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                # handle unseen labels gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[col] = le.transform(df[col])
        return df

    def _engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add interaction/ratio features for better signal."""
        df = df.copy()
        df["charges_per_month"] = df["total_charges"] / (df["tenure"] + 1)
        df["is_long_tenure"] = (df["tenure"] > 24).astype(int)
        df["high_monthly_charges"] = (df["monthly_charges"] > 70).astype(int)
        return df

    def _scale_numerical(self, df: pd.DataFrame, fit: bool = False) -> pd.DataFrame:
        num_cols = NUMERICAL + ["charges_per_month"]
        num_cols = [c for c in num_cols if c in df.columns]
        if fit:
            df[num_cols] = self.scaler.fit_transform(df[num_cols])
        else:
            df[num_cols] = self.scaler.transform(df[num_cols])
        return df

    # ── Public API ────────────────────────────────────────────────────────────

    def fit_transform(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Full preprocessing on training data (fit + transform)."""
        df = df.copy()
        df = self._drop_unusable(df)
        df = self._handle_missing(df)
        df = self._engineer_features(df)

        # Encode target
        y = (df[TARGET].str.lower() == "yes").astype(int)
        df = df.drop(columns=[TARGET])

        df = self._encode_categorical(df, fit=True)
        df = self._scale_numerical(df, fit=True)

        self.feature_names = df.columns.tolist()
        self._fitted = True

        logger.info(f"Preprocessing fitted | Features: {len(self.feature_names)}")
        return df, y

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted encoders/scaler."""
        if not self._fitted:
            raise RuntimeError("Call fit_transform first.")
        df = df.copy()
        df = self._drop_unusable(df)
        df = self._handle_missing(df)
        df = self._engineer_features(df)

        # Drop target if present
        if TARGET in df.columns:
            df = df.drop(columns=[TARGET])

        df = self._encode_categorical(df, fit=False)
        df = self._scale_numerical(df, fit=False)

        # Ensure column order
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0
        return df[self.feature_names]

    def save(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / "preprocessor.pkl")
        logger.info(f"Preprocessor saved → {path / 'preprocessor.pkl'}")

    @classmethod
    def load(cls, path: Path) -> "ChurnPreprocessor":
        obj = joblib.load(path / "preprocessor.pkl")
        logger.info(f"Preprocessor loaded ← {path / 'preprocessor.pkl'}")
        return obj


def run_preprocessing(
    raw_path: str = "data/raw/churn_raw.csv",
    processed_dir: str = "data/processed",
    artifact_dir: str = "models/artifacts",
    test_size: float = 0.20,
    random_state: int = 42,
) -> dict:
    """
    Full preprocessing run:
    1. Load raw data
    2. Fit ChurnPreprocessor on training split
    3. Apply SMOTE to balance training classes
    4. Save processed splits + preprocessor artifact
    Returns dict with shapes and class distribution info.
    """
    logger.info("=== Starting Preprocessing Pipeline ===")

    # 1. Load
    raw_path = Path(raw_path)
    df = pd.read_csv(raw_path)
    logger.info(f"Raw data loaded: {df.shape} | Churn rate: {(df['churn']=='Yes').mean():.1%}")

    # 2. Split BEFORE fit (prevents data leakage)
    df_train, df_test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df[TARGET]
    )

    # 3. Fit on train, transform both
    preprocessor = ChurnPreprocessor()
    X_train, y_train = preprocessor.fit_transform(df_train)
    X_test = preprocessor.transform(df_test)
    y_test = (df_test[TARGET].str.lower() == "yes").astype(int).values

    logger.info(f"Train class dist before SMOTE: {dict(pd.Series(y_train).value_counts())}")

    # 4. SMOTE to handle imbalance
    smote = SMOTE(random_state=random_state)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)
    logger.info(f"Train class dist after  SMOTE: {dict(pd.Series(y_train_bal).value_counts())}")

    # 5. Save
    processed_dir = Path(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)

    X_train_df = pd.DataFrame(X_train_bal, columns=preprocessor.feature_names)
    X_train_df["churn"] = y_train_bal
    X_test_df = pd.DataFrame(X_test, columns=preprocessor.feature_names)
    X_test_df["churn"] = y_test

    X_train_df.to_csv(processed_dir / "train.csv", index=False)
    X_test_df.to_csv(processed_dir / "test.csv", index=False)

    preprocessor.save(Path(artifact_dir))

    logger.info("=== Preprocessing Complete ===")
    return {
        "train_shape": X_train_df.shape,
        "test_shape": X_test_df.shape,
        "features": preprocessor.feature_names,
        "churn_rate_raw": round((df["churn"] == "Yes").mean(), 4),
    }


if __name__ == "__main__":
    results = run_preprocessing()
    print(results)
