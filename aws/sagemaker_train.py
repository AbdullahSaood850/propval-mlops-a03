"""
PropVal Analytics — SageMaker AI training + inference script
============================================================
Entry point for the SageMaker scikit-learn container (framework 1.2-1).
The same file serves both phases:

* TRAINING  (`python sagemaker_train.py --max-iter ...` inside a Training Job)
  Reads the `train` and `eval` channels, fits the winning Airflow pipeline
  (impute -> scale -> HistGradientBoostingRegressor, random_state=42),
  scores it on the held-out set and writes model.joblib + metadata.json to
  SM_MODEL_DIR. SageMaker tars that folder into model.tar.gz in S3.

* INFERENCE (serverless endpoint) via the four handler hooks:
  model_fn -> input_fn -> predict_fn -> output_fn

Request contract (application/json), any of:
    {"instances": [{<8 features>}, ...]}     <- what app/model_store.py sends
    [{<8 features>}, ...]
    {<8 features>}
Response: {"predictions": [...], "model_version": "...", "model_family": "..."}

Kept compatible with the container's Python 3.8 / scikit-learn 1.2:
no `X | Y` runtime annotations, no match statements, no newer sklearn args.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Any, Dict, List

# Serverless containers get a small CPU share, and HistGradientBoosting's
# OpenMP pool sized for the host's cores can stall inside the gevent workers
# of the serving stack. Must be set before numpy/sklearn load OpenMP.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib  # noqa: E402
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
]
TARGET = "MedHouseVal"
MODEL_FILE = "model.joblib"
META_FILE = "metadata.json"


# =============================================================================
# Training
# =============================================================================
def _read_channel(channel_dir: str) -> pd.DataFrame:
    """Concatenate every CSV in a SageMaker input channel directory."""
    files = sorted(f for f in os.listdir(channel_dir) if f.endswith(".csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files in channel {channel_dir}")
    frame = pd.concat([pd.read_csv(os.path.join(channel_dir, f)) for f in files],
                      ignore_index=True)
    missing = [c for c in FEATURES + [TARGET] if c not in frame.columns]
    if missing:
        raise ValueError(f"{channel_dir}: missing columns {missing}")
    if frame[FEATURES + [TARGET]].isnull().any().any():
        raise ValueError(f"{channel_dir}: null values present")
    return frame


def build_pipeline(args: argparse.Namespace) -> Pipeline:
    """Mirror of include/ml/train.py 'hist_gb' (the Airflow-promoted champion)."""
    return Pipeline(steps=[
        ("preprocessor", Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])),
        ("model", HistGradientBoostingRegressor(
            max_iter=args.max_iter,
            learning_rate=args.learning_rate,
            max_leaf_nodes=args.max_leaf_nodes,
            min_samples_leaf=args.min_samples_leaf,
            l2_regularization=args.l2_regularization,
            early_stopping=False,
            random_state=args.random_state,
        )),
    ])


def train(args: argparse.Namespace) -> None:
    train_df = _read_channel(args.train)
    eval_df = _read_channel(args.eval)
    print(f"Training rows: {len(train_df):,} | eval rows: {len(eval_df):,}")

    pipeline = build_pipeline(args)
    started = time.time()
    pipeline.fit(train_df[FEATURES], train_df[TARGET])
    fit_seconds = time.time() - started

    preds = pipeline.predict(eval_df[FEATURES])
    y_eval = eval_df[TARGET]
    metrics = {
        "rmse": round(float(np.sqrt(mean_squared_error(y_eval, preds))), 4),
        "mae": round(float(mean_absolute_error(y_eval, preds)), 4),
        "r2": round(float(r2_score(y_eval, preds)), 4),
    }
    # SageMaker scrapes these "name=value;" lines into Training Job metrics.
    print("eval_rmse={rmse}; eval_mae={mae}; eval_r2={r2};".format(**metrics))
    print(f"Fit time: {fit_seconds:.1f}s")

    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(pipeline, os.path.join(args.model_dir, MODEL_FILE), compress=3)
    metadata = {
        "model_version": args.model_version,
        "model_family": "HistGradientBoostingRegressor",
        "feature_names": FEATURES,
        "train_rows": int(len(train_df)),
        "eval_rows": int(len(eval_df)),
        "random_state": args.random_state,
        "fit_seconds": round(fit_seconds, 2),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "trained_on": "sagemaker-training-job",
        **metrics,
    }
    with open(os.path.join(args.model_dir, META_FILE), "w") as fh:
        json.dump(metadata, fh, indent=2)
    print(json.dumps(metadata, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    # Hyperparameters (passed by the estimator as --kebab-case CLI args)
    p.add_argument("--max-iter", type=int, default=600)
    p.add_argument("--learning-rate", type=float, default=0.06)
    p.add_argument("--max-leaf-nodes", type=int, default=48)
    p.add_argument("--min-samples-leaf", type=int, default=20)
    p.add_argument("--l2-regularization", type=float, default=0.5)
    p.add_argument("--random-state", type=int, default=42)
    p.add_argument("--model-version", type=str, default="2.0.0")
    # SageMaker-provided locations (overridable for local dry runs)
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "model"))
    p.add_argument("--train", default=os.environ.get("SM_CHANNEL_TRAIN", "data/sm/train"))
    p.add_argument("--eval", default=os.environ.get("SM_CHANNEL_EVAL", "data/sm/eval"))
    return p.parse_args()


# =============================================================================
# Inference handlers (called by the SageMaker scikit-learn serving stack)
# =============================================================================
def _log(msg: str) -> None:
    # print + flush lands in the endpoint's CloudWatch log stream immediately.
    print(f"[propval] {msg}", flush=True)


def model_fn(model_dir: str) -> Dict[str, Any]:
    """Load the pipeline and its metadata once per container."""
    started = time.time()
    _log(f"model_fn: loading from {model_dir}: {sorted(os.listdir(model_dir))}")
    pipeline = joblib.load(os.path.join(model_dir, MODEL_FILE))
    meta_path = os.path.join(model_dir, META_FILE)
    metadata = {}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            metadata = json.load(fh)
    # Warm-up so the first real request doesn't pay first-predict costs.
    pipeline.predict(pd.DataFrame([[3.0, 30.0, 5.0, 1.0, 1000.0, 3.0, 36.0, -120.0]],
                                  columns=FEATURES))
    _log(f"model_fn: ready v{metadata.get('model_version')} in {time.time() - started:.2f}s")
    return {"pipeline": pipeline, "metadata": metadata}


def _records_to_frame(records: List[Dict[str, Any]]) -> pd.DataFrame:
    if not records:
        raise ValueError("Request contains no records")
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Record {i} is not a JSON object")
        missing = [f for f in FEATURES if f not in rec]
        if missing:
            raise ValueError(f"Record {i} is missing features: {missing}")
    frame = pd.DataFrame(records)[FEATURES]
    try:
        return frame.astype(float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"All features must be numeric: {exc}")


def input_fn(request_body: Any, content_type: str = "application/json") -> pd.DataFrame:
    """Deserialize JSON (single / list / {"instances": [...]}) or headerless CSV."""
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")
    ctype = (content_type or "application/json").split(";")[0].strip().lower()
    _log(f"input_fn: content_type={ctype} bytes={len(request_body)}")

    if ctype == "application/json":
        payload = json.loads(request_body)
        if isinstance(payload, dict) and "instances" in payload:
            payload = payload["instances"]
        records = payload if isinstance(payload, list) else [payload]
        return _records_to_frame(records)
    if ctype == "text/csv":
        rows = [line for line in request_body.strip().splitlines() if line.strip()]
        values = [[float(v) for v in row.split(",")] for row in rows]
        if any(len(v) != len(FEATURES) for v in values):
            raise ValueError(f"Each CSV row needs {len(FEATURES)} values in order {FEATURES}")
        return pd.DataFrame(values, columns=FEATURES)
    raise ValueError(f"Unsupported content type: {content_type}")


def predict_fn(input_data: pd.DataFrame, model: Dict[str, Any]) -> Dict[str, Any]:
    from threadpoolctl import threadpool_limits  # ships with scikit-learn

    started = time.time()
    with threadpool_limits(limits=1):
        preds = model["pipeline"].predict(input_data)
    _log(f"predict_fn: {len(preds)} row(s) in {(time.time() - started) * 1000:.1f} ms")
    return {
        "predictions": [round(float(p), 4) for p in preds],
        "model_version": model["metadata"].get("model_version"),
        "model_family": model["metadata"].get("model_family"),
    }


def output_fn(prediction: Dict[str, Any], accept: str = "application/json"):
    if accept and "json" not in accept and "*/*" not in accept:
        raise ValueError(f"Unsupported accept type: {accept}")
    return json.dumps(prediction), "application/json"


if __name__ == "__main__":
    train(parse_args())
