"""
PropVal Analytics — Model Training
==================================
Builds and fits complete scikit-learn Pipelines (preprocessing + estimator)
and serializes them with joblib. Used three ways:

  * Prerequisite CLI — Champion v1.0 baseline on baseline_train.csv:
        python include/ml/train.py --data-path data/baseline_train.csv \
            --model-name ridge --output-path artifacts/champion/model.joblib
  * Airflow DAG 1 — Model A (random_forest) and Model B (hist_gb) are trained
    in parallel tasks via train_model().
  * aws/sagemaker_train.py mirrors the winning hist_gb configuration.

Hyperparameters were tuned on baseline_train + new_batch (16,512 rows) and
scored on eval_holdout.csv (laptop CPU, 4 cores):

  model                       fit time   holdout R2   artifact (compress=3)
  Ridge (alpha=1.0)             <1 s       0.6165        <0.1 MB
  RandomForest (starter)        ~7 s       0.8154        ~30 MB
  RandomForest (tuned, below)   ~5 s       0.8224        ~25 MB
  HistGB (starter)              ~2 s       0.8439         ~1 MB
  HistGB (tuned, below)       ~7-17 s      0.8604        ~1.5 MB

A fully grown forest (300 trees, no depth cap) only reached R2 0.8258 but
weighed ~58 MB compressed / ~193 MB raw, so the forest is deliberately
capped — model size matters for the Docker image and SageMaker tarball.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

try:
    from include.ml.preprocess import build_preprocessor, split_features_target
except ImportError:  # executed as a plain script: python include/ml/train.py
    from preprocess import build_preprocessor, split_features_target

# Human-readable family names written into metrics.json / shown by /model/info.
MODEL_FAMILIES = {
    "ridge": "Ridge",
    "random_forest": "RandomForestRegressor",
    "hist_gb": "HistGradientBoostingRegressor",
}

# joblib compression level: ~3-4x smaller files for a negligible load-time cost.
JOBLIB_COMPRESS = 3


def build_model_pipeline(model_name: str, random_state: int = 42) -> Pipeline:
    """Construct a complete preprocessing + estimator Pipeline by model name."""
    name = model_name.lower().strip()

    if name == "ridge":
        estimator = Ridge(alpha=1.0)
    elif name == "random_forest":
        # Model A. Depth cap + leaf floor keep each tree compact; sampling half
        # the features per split decorrelates trees (better than the starter's
        # all-features setting) without needing more of them.
        estimator = RandomForestRegressor(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=3,
            max_features=0.5,
            random_state=random_state,
            n_jobs=-1,
        )
    elif name == "hist_gb":
        # Model B. Many small, shrunken steps (lr 0.06 x 600 iters) with
        # leaf-count-limited trees and mild L2. early_stopping is disabled so
        # the fit is fully deterministic and doesn't carve off a validation
        # split from the training data.
        estimator = HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.06,
            max_leaf_nodes=48,
            min_samples_leaf=20,
            l2_regularization=0.5,
            early_stopping=False,
            random_state=random_state,
        )
    else:
        raise ValueError(
            f"Unsupported model_name '{model_name}'. "
            f"Choose from: {', '.join(MODEL_FAMILIES)}."
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


def train_model(
    data_path: str | Path,
    output_path: str | Path,
    model_name: str = "ridge",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Load a training CSV, fit the Pipeline, save model.joblib.

    Returns a small, JSON-serializable summary (safe to pass through XCom).
    """
    df = pd.read_csv(data_path)
    X_train, y_train = split_features_target(df)

    pipeline = build_model_pipeline(model_name=model_name, random_state=random_state)
    started = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - started

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_file, compress=JOBLIB_COMPRESS)

    print(
        f"Trained '{model_name}' on {len(X_train):,} rows in {fit_seconds:.1f}s "
        f"-> saved to '{out_file}' ({out_file.stat().st_size / 1e6:.1f} MB)"
    )
    return {
        "model_name": model_name,
        "model_family": MODEL_FAMILIES[model_name],
        "model_path": str(out_file),
        "train_rows": int(len(X_train)),
        "fit_seconds": round(fit_seconds, 2),
        "random_state": random_state,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a PropVal housing valuation model pipeline."
    )
    parser.add_argument(
        "--data-path",
        type=str,
        default="data/baseline_train.csv",
        help="Path to the training CSV file.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="ridge",
        choices=list(MODEL_FAMILIES),
        help="Model family to train (default: ridge).",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="artifacts/champion/model.joblib",
        help="Destination path for serialized model.joblib.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Fixed random seed (default: 42).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_model(
        data_path=args.data_path,
        output_path=args.output_path,
        model_name=args.model_name,
        random_state=args.seed,
    )
