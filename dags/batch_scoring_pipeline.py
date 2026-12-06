"""
## PropVal — Scheduled Batch Scoring & Monitoring (DAG 2)

Scores `data/incoming_scoring.csv` with whatever champion is currently
installed, every six hours, independently of the daily retraining DAG.

```
check_inputs_and_model -> run_batch_inference -+-> save_batch_predictions   (artifacts/predictions/batch_<run_id>.csv)
                                               +-> compute_monitoring_stats (artifacts/batch_stats.json -> GET /stats)
```

`run_batch_inference` writes the raw prediction vector to the run's scratch
folder (`.npy`); the two fan-out tasks read it from disk, so only paths and
counts travel through XCom.

### Failure / retry demo
`retries=2` with a short `retry_delay` (20 s). Rename
`data/incoming_scoring.csv`, trigger the DAG, and watch
`check_inputs_and_model` fail -> up_for_retry -> fail (3 attempts in ~1 min).
Restore the file and trigger again for a clean recovery run.
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pendulum
from airflow.sdk import dag, get_current_context, task

log = logging.getLogger(__name__)

RUN_PREFIX = "batch"
EXTREME_LOW, EXTREME_HIGH = 0.5, 5.0  # $50k / $500k: dataset's practical floor & cap


@dag(
    dag_id="batch_scoring_pipeline",
    description="Score incoming records with the active champion and publish monitoring stats.",
    schedule="0 */6 * * *",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        # Short on purpose so the failure -> retry -> recovery demo finishes in
        # about a minute. In production you'd use minutes plus exponential backoff.
        "retry_delay": timedelta(seconds=20),
    },
    tags=["propval", "inference", "monitoring"],
    doc_md=__doc__,
)
def batch_scoring_pipeline():
    @task
    def check_inputs_and_model() -> dict:
        """Pre-flight guard: required files exist and pass schema checks."""
        import joblib
        import pandas as pd

        from include.ml import registry as reg
        from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

        missing = [
            str(p) for p in (reg.CHAMPION_MODEL, reg.CHAMPION_METRICS, reg.INCOMING_SCORING)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(f"Pre-flight failed, missing required file(s): {missing}")

        # metrics.json must carry the champion contract fields.
        metrics = reg.read_champion_metrics()

        # incoming_scoring.csv: 8 features, no nulls, numeric, in range, no target leak.
        incoming = pd.read_csv(reg.INCOMING_SCORING)
        validate_dataframe(incoming, require_target=False)
        extra = sorted(set(incoming.columns) - set(FEATURE_COLUMNS))
        if extra:
            raise ValueError(f"Unexpected columns in incoming_scoring.csv: {extra}")

        # The model must actually load and expect the same 8 features.
        model = joblib.load(reg.CHAMPION_MODEL)
        expected = list(getattr(model, "feature_names_in_", FEATURE_COLUMNS))
        if expected != FEATURE_COLUMNS:
            raise ValueError(f"Champion expects features {expected}, not {FEATURE_COLUMNS}")

        log.info(
            "Pre-flight OK: champion v%s (%s), %d incoming rows x %d features",
            metrics["model_version"], metrics["model_family"], len(incoming), incoming.shape[1],
        )
        return {
            "model_version": metrics["model_version"],
            "model_family": metrics["model_family"],
            "input_rows": int(len(incoming)),
        }

    @task
    def run_batch_inference(preflight: dict) -> dict:
        """Predict every incoming row with the active champion."""
        import joblib
        import numpy as np
        import pandas as pd

        from include.ml import registry as reg
        from include.ml.preprocess import FEATURE_COLUMNS

        run_id = get_current_context()["run_id"]
        reg.prune_run_dirs(RUN_PREFIX, keep=5)
        workdir = reg.run_dir(RUN_PREFIX, run_id)

        model = joblib.load(reg.CHAMPION_MODEL)
        version = reg.read_champion_metrics()["model_version"]
        if version != preflight["model_version"]:
            # A promotion landed between the guard and now — record the version
            # actually used rather than failing the run.
            log.warning("Champion changed since pre-flight (v%s -> v%s); scoring with v%s",
                        preflight["model_version"], version, version)

        features = pd.read_csv(reg.INCOMING_SCORING)[FEATURE_COLUMNS]
        preds = model.predict(features).astype(float)

        preds_path = workdir / "predictions.npy"
        np.save(preds_path, preds)
        log.info("Scored %d rows with champion v%s -> %s", len(preds), version, preds_path)
        return {
            "predictions_path": str(preds_path),
            "record_count": int(len(preds)),
            "model_version": version,
            "scored_at": reg.utc_now(),
        }

    @task
    def save_batch_predictions(inference: dict) -> dict:
        """Join predictions back onto inputs -> artifacts/predictions/batch_<run_id>.csv"""
        import numpy as np
        import pandas as pd

        from include.ml import registry as reg

        run_id = get_current_context()["run_id"]
        preds = np.load(inference["predictions_path"])
        out = pd.read_csv(reg.INCOMING_SCORING)
        if len(out) != len(preds):
            raise ValueError(f"Row mismatch: {len(out)} inputs vs {len(preds)} predictions")

        out["predicted_median_value"] = np.round(preds, 4)
        out["model_version"] = inference["model_version"]
        out["scored_at"] = inference["scored_at"]
        out["run_id"] = run_id

        reg.PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        path = reg.PREDICTIONS_DIR / f"batch_{reg.safe_run_id(run_id)}.csv"
        out.to_csv(path, index=False)
        log.info("Saved %d timestamped predictions to %s", len(out), path)
        return {"predictions_csv": str(path), "rows": int(len(out))}

    @task
    def compute_monitoring_stats(inference: dict) -> dict:
        """Summarise the prediction distribution -> artifacts/batch_stats.json"""
        import numpy as np

        from include.ml import registry as reg

        preds = np.load(inference["predictions_path"])
        extreme = int(((preds < EXTREME_LOW) | (preds > EXTREME_HIGH)).sum())
        stats = {
            "record_count": int(preds.size),
            "mean_prediction": round(float(preds.mean()), 4),
            "min_prediction": round(float(preds.min()), 4),
            "max_prediction": round(float(preds.max()), 4),
            "extreme_prediction_count": extreme,
            "extreme_thresholds": {"low": EXTREME_LOW, "high": EXTREME_HIGH},
            "model_version": inference["model_version"],
            "generated_at": reg.utc_now(),
            "run_id": get_current_context()["run_id"],
        }
        reg.atomic_write_json(reg.BATCH_STATS, stats)
        log.info("Monitoring stats written to %s: %s", reg.BATCH_STATS, stats)
        return stats

    inference = run_batch_inference(check_inputs_and_model())
    [save_batch_predictions(inference), compute_monitoring_stats(inference)]


batch_scoring_pipeline()
