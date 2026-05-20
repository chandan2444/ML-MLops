"""
Master pipeline orchestrator.
Runs the full pipeline: data generation → preprocessing → training → evaluation.
Can be run stage-by-stage or end-to-end.
"""

import argparse
import logging
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("pipeline.log", mode="w"),
    ],
)
logger = logging.getLogger("pipeline")


def run_data_generation():
    logger.info("━━━ [STAGE 1/4] Data Generation ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.data.generate_data import generate_churn_dataset
    from pathlib import Path

    out = Path("data/raw")
    out.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset(n_samples=5000)
    df.to_csv(out / "churn_raw.csv", index=False)
    churn_rate = (df["churn"] == "Yes").mean()
    logger.info(f"✅ Dataset: {len(df)} rows | Churn rate: {churn_rate:.1%}")
    return True


def run_preprocessing():
    logger.info("━━━ [STAGE 2/4] Preprocessing ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.data.preprocess import run_preprocessing
    result = run_preprocessing(
        raw_path="data/raw/churn_raw.csv",
        processed_dir="data/processed",
        artifact_dir="models/artifacts",
    )
    logger.info(f"✅ Processed | Train: {result['train_shape']} | Test: {result['test_shape']}")
    return result


def run_training(n_iter: int = 15):
    logger.info("━━━ [STAGE 3/4] Model Training ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.model.train import ChurnModelTrainer
    trainer = ChurnModelTrainer(n_iter=n_iter, cv_folds=5)
    meta = trainer.run()
    logger.info(f"✅ Best model: {meta['best_model_name']} | ROC-AUC: {meta['metrics']['roc_auc']}")
    return meta


def run_evaluation():
    logger.info("━━━ [STAGE 4/4] Evaluation ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    from src.model.evaluate import run_evaluation
    charts = run_evaluation(
        artifact_dir="models/artifacts",
        processed_dir="data/processed",
        charts_dir="reports/charts",
    )
    logger.info(f"✅ {len(charts)} charts generated → reports/charts/")
    return charts


def main():
    parser = argparse.ArgumentParser(description="Churn Predictor MLOps Pipeline")
    parser.add_argument(
        "--stage",
        choices=["all", "data", "preprocess", "train", "evaluate"],
        default="all",
        help="Which pipeline stage to run (default: all)",
    )
    parser.add_argument(
        "--n-iter", type=int, default=15,
        help="Number of iterations for hyperparameter tuning (default: 15)"
    )
    args = parser.parse_args()

    start = time.time()
    logger.info("╔══════════════════════════════════════════════════════════════╗")
    logger.info("║      Customer Churn Predictor — MLOps Pipeline               ║")
    logger.info("╚══════════════════════════════════════════════════════════════╝")

    stages_map = {
        "data": [run_data_generation],
        "preprocess": [run_preprocessing],
        "train": [lambda: run_training(args.n_iter)],
        "evaluate": [run_evaluation],
        "all": [
            run_data_generation,
            run_preprocessing,
            lambda: run_training(args.n_iter),
            run_evaluation,
        ],
    }

    for stage_fn in stages_map[args.stage]:
        stage_fn()

    elapsed = round(time.time() - start, 1)
    logger.info(f"\n🏁 Pipeline completed in {elapsed}s. Artifacts saved to models/artifacts/")


if __name__ == "__main__":
    main()
