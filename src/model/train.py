"""
Model Training Pipeline.
Trains XGBoost and Random Forest with hyperparameter tuning via RandomizedSearchCV.
Tracks experiments with MLflow. Saves the best model artifact.
"""

import json
import logging
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from xgboost import XGBClassifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

# ─── Hyperparameter Grids ─────────────────────────────────────────────────────

XGB_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [3, 4, 5, 6, 7],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
    "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
    "reg_alpha": [0, 0.1, 0.5, 1.0],
    "reg_lambda": [1.0, 1.5, 2.0],
    "min_child_weight": [1, 3, 5],
}

RF_PARAM_DIST = {
    "n_estimators": [100, 200, 300, 400],
    "max_depth": [None, 5, 10, 15, 20],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "max_features": ["sqrt", "log2", 0.5],
    "bootstrap": [True, False],
    "class_weight": ["balanced", "balanced_subsample", None],
}


# ─── Evaluation Helpers ───────────────────────────────────────────────────────

def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """Return a dict of evaluation metrics."""
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1_score": round(f1_score(y_true, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
    }


# ─── Model Trainer ────────────────────────────────────────────────────────────

class ChurnModelTrainer:
    """
    Trains, tunes, evaluates, and persists the churn prediction model.
    Integrates with MLflow for experiment tracking.
    """

    def __init__(
        self,
        processed_dir: str = "data/processed",
        artifact_dir: str = "models/artifacts",
        mlflow_tracking_uri: str = "mlruns",
        experiment_name: str = "churn-predictor",
        n_iter: int = 20,
        cv_folds: int = 5,
        random_state: int = 42,
    ):
        self.processed_dir = Path(processed_dir)
        self.artifact_dir = Path(artifact_dir)
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.experiment_name = experiment_name
        self.n_iter = n_iter
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.artifact_dir.mkdir(parents=True, exist_ok=True)

    def _load_data(self):
        train_df = pd.read_csv(self.processed_dir / "train.csv")
        test_df = pd.read_csv(self.processed_dir / "test.csv")
        X_train = train_df.drop(columns=["churn"]).values
        y_train = train_df["churn"].values
        X_test = test_df.drop(columns=["churn"]).values
        y_test = test_df["churn"].values
        feature_names = train_df.drop(columns=["churn"]).columns.tolist()
        return X_train, y_train, X_test, y_test, feature_names

    def _tune_model(self, model, param_dist: dict, X_train, y_train, model_name: str):
        logger.info(f"Tuning {model_name} with {self.n_iter} iterations, {self.cv_folds}-fold CV…")
        cv = StratifiedKFold(n_splits=self.cv_folds, shuffle=True, random_state=self.random_state)
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_dist,
            n_iter=self.n_iter,
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            random_state=self.random_state,
            verbose=1,
            refit=True,
        )
        t0 = time.time()
        search.fit(X_train, y_train)
        elapsed = round(time.time() - t0, 2)
        logger.info(f"{model_name} best CV ROC-AUC: {search.best_score_:.4f} | Time: {elapsed}s")
        return search.best_estimator_, search.best_params_, search.best_score_

    def _train_single(self, model_name: str, model, param_dist: dict, X_train, y_train, X_test, y_test, feature_names):
        """Train one model, log to MLflow, return metrics."""
        mlflow.set_tracking_uri(self.mlflow_tracking_uri)
        mlflow.set_experiment(self.experiment_name)

        with mlflow.start_run(run_name=model_name) as run:
            best_model, best_params, cv_auc = self._tune_model(
                model, param_dist, X_train, y_train, model_name
            )

            y_pred = best_model.predict(X_test)
            y_proba = best_model.predict_proba(X_test)[:, 1]
            metrics = compute_metrics(y_test, y_pred, y_proba)

            # Log to MLflow
            mlflow.log_params(best_params)
            mlflow.log_metrics(metrics)
            mlflow.log_metric("cv_roc_auc", round(cv_auc, 4))
            mlflow.log_param("model_type", model_name)
            mlflow.log_param("n_features", len(feature_names))
            mlflow.sklearn.log_model(best_model, artifact_path=f"model_{model_name}")

            run_id = run.info.run_id
            logger.info(f"{model_name} Test Metrics: {metrics}")
            logger.info(f"MLflow run_id: {run_id}")

        return best_model, metrics, run_id

    def run(self) -> Dict[str, Any]:
        """Train both models, select best, save artifacts."""
        logger.info("=== Starting Model Training Pipeline ===")
        X_train, y_train, X_test, y_test, feature_names = self._load_data()
        logger.info(f"Train: {X_train.shape} | Test: {X_test.shape}")

        candidates = {
            "XGBoost": (
                XGBClassifier(
                    use_label_encoder=False,
                    eval_metric="logloss",
                    random_state=self.random_state,
                    n_jobs=-1,
                ),
                XGB_PARAM_DIST,
            ),
            "RandomForest": (
                RandomForestClassifier(random_state=self.random_state, n_jobs=-1),
                RF_PARAM_DIST,
            ),
        }

        results = {}
        for name, (model, params) in candidates.items():
            m, metrics, run_id = self._train_single(
                name, model, params, X_train, y_train, X_test, y_test, feature_names
            )
            results[name] = {"model": m, "metrics": metrics, "run_id": run_id}

        # Select best model by ROC-AUC
        best_name = max(results, key=lambda n: results[n]["metrics"]["roc_auc"])
        best_model = results[best_name]["model"]
        best_metrics = results[best_name]["metrics"]
        logger.info(f"🏆 Best model: {best_name} | ROC-AUC: {best_metrics['roc_auc']}")

        # Save artifacts
        joblib.dump(best_model, self.artifact_dir / "best_model.pkl")

        meta = {
            "best_model_name": best_name,
            "metrics": best_metrics,
            "feature_names": feature_names,
            "mlflow_run_id": results[best_name]["run_id"],
            "all_results": {
                name: {k: v for k, v in r.items() if k != "model"}
                for name, r in results.items()
            },
        }
        with open(self.artifact_dir / "training_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

        # Classification report
        y_pred = best_model.predict(X_test)
        report = classification_report(y_test, y_pred, target_names=["No Churn", "Churn"])
        logger.info(f"\n{report}")

        # Feature importances
        if hasattr(best_model, "feature_importances_"):
            fi = pd.DataFrame(
                {"feature": feature_names, "importance": best_model.feature_importances_}
            ).sort_values("importance", ascending=False)
            fi.to_csv(self.artifact_dir / "feature_importances.csv", index=False)

        logger.info("=== Training Complete ===")
        return meta


if __name__ == "__main__":
    trainer = ChurnModelTrainer(n_iter=15, cv_folds=5)
    results = trainer.run()
    print("\n📊 Training Summary:")
    print(json.dumps({k: v for k, v in results.items() if k != "all_results"}, indent=2))
