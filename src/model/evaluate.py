"""
Model Evaluation Module.
Generates all evaluation charts: confusion matrix, ROC curve,
precision-recall curve, and feature importance bar chart.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    confusion_matrix,
    roc_auc_score,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

PALETTE = {
    "bg": "#0f1117",
    "surface": "#1a1f2e",
    "accent": "#6366f1",
    "accent2": "#22d3ee",
    "text": "#e2e8f0",
    "muted": "#64748b",
    "danger": "#ef4444",
    "success": "#22c55e",
}

plt.rcParams.update({
    "figure.facecolor": PALETTE["bg"],
    "axes.facecolor": PALETTE["surface"],
    "axes.edgecolor": PALETTE["muted"],
    "axes.labelcolor": PALETTE["text"],
    "xtick.color": PALETTE["text"],
    "ytick.color": PALETTE["text"],
    "text.color": PALETTE["text"],
    "grid.color": PALETTE["muted"],
    "grid.alpha": 0.3,
    "font.family": "DejaVu Sans",
})


def _save_fig(fig: plt.Figure, path: Path, name: str) -> str:
    out = path / name
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    logger.info(f"Saved chart → {out}")
    return str(out)


def plot_confusion_matrix(y_true, y_pred, save_dir: Path) -> str:
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Purples",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"],
        ax=ax, linewidths=0.5, linecolor=PALETTE["muted"],
        annot_kws={"size": 14, "weight": "bold"},
    )
    ax.set_title("Confusion Matrix", fontsize=14, weight="bold", pad=12)
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual", fontsize=11)
    fig.tight_layout()
    return _save_fig(fig, save_dir, "confusion_matrix.png")


def plot_roc_curve(y_true, y_proba, save_dir: Path) -> str:
    from sklearn.metrics import roc_curve, auc
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=PALETTE["accent"], lw=2.5, label=f"ROC (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], color=PALETTE["muted"], lw=1.5, linestyle="--", label="Random")
    ax.fill_between(fpr, tpr, alpha=0.15, color=PALETTE["accent"])
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=11)
    ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve", fontsize=14, weight="bold", pad=12)
    ax.legend(loc="lower right", facecolor=PALETTE["surface"], edgecolor=PALETTE["muted"])
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _save_fig(fig, save_dir, "roc_curve.png")


def plot_precision_recall(y_true, y_proba, save_dir: Path) -> str:
    from sklearn.metrics import precision_recall_curve, average_precision_score
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color=PALETTE["accent2"], lw=2.5, label=f"AP = {ap:.3f}")
    ax.fill_between(recall, precision, alpha=0.15, color=PALETTE["accent2"])
    ax.set_xlabel("Recall", fontsize=11)
    ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curve", fontsize=14, weight="bold", pad=12)
    ax.legend(facecolor=PALETTE["surface"], edgecolor=PALETTE["muted"])
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return _save_fig(fig, save_dir, "precision_recall_curve.png")


def plot_feature_importance(feature_csv: Path, save_dir: Path, top_n: int = 15) -> str:
    fi = pd.read_csv(feature_csv).head(top_n)

    fig, ax = plt.subplots(figsize=(7, 6))
    bars = ax.barh(
        fi["feature"][::-1], fi["importance"][::-1],
        color=PALETTE["accent"], edgecolor="none", height=0.65,
    )
    # Gradient coloring
    for i, bar in enumerate(bars):
        alpha = 0.5 + 0.5 * (i / len(bars))
        bar.set_alpha(alpha)

    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Top {top_n} Feature Importances", fontsize=14, weight="bold", pad=12)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save_fig(fig, save_dir, "feature_importance.png")


def run_evaluation(
    artifact_dir: str = "models/artifacts",
    processed_dir: str = "data/processed",
    charts_dir: str = "reports/charts",
) -> dict:
    """Load best model and generate all evaluation artifacts."""
    logger.info("=== Starting Model Evaluation ===")

    artifact_path = Path(artifact_dir)
    charts_path = Path(charts_dir)
    charts_path.mkdir(parents=True, exist_ok=True)

    model = joblib.load(artifact_path / "best_model.pkl")
    test_df = pd.read_csv(Path(processed_dir) / "test.csv")
    X_test = test_df.drop(columns=["churn"]).values
    y_test = test_df["churn"].values

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    charts = {}
    charts["confusion_matrix"] = plot_confusion_matrix(y_test, y_pred, charts_path)
    charts["roc_curve"] = plot_roc_curve(y_test, y_proba, charts_path)
    charts["precision_recall"] = plot_precision_recall(y_test, y_proba, charts_path)

    fi_path = artifact_path / "feature_importances.csv"
    if fi_path.exists():
        charts["feature_importance"] = plot_feature_importance(fi_path, charts_path)

    logger.info("=== Evaluation Complete ===")
    return charts


if __name__ == "__main__":
    charts = run_evaluation()
    print("Charts generated:", charts)
