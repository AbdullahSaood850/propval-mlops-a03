"""
## PropVal — Retrain & Champion/Challenger Promotion (DAG 1)

Daily retraining with a gated, auditable model swap:

```
merge_training_data -> validate_training_table -+-> train_random_forest -> evaluate_random_forest -+
                                                +-> train_hist_gb       -> evaluate_hist_gb       -+
                                                                                                   |
        decide_promotion (@task.branch) <------------------------------------------------------- --+
            |-- promote_challenger      (archive old champion, install winner, bump semver)
            +-- keep_current_champion   (log comparison + reason, touch nothing)
                          \-- log_pipeline_summary (NONE_FAILED_MIN_ONE_SUCCESS)
```

**XCom policy:** tasks exchange only small JSON dicts (row counts, metrics,
file paths). DataFrames and fitted models live on disk under
`artifacts/runs/retrain__<run_id>/` and are referenced by path.

**Gate:** promote only if best challenger R2 >= 0.78 **and** dR2 >= +0.005
over the current champion (`include/ml/registry.py::promotion_decision`).
"""

from __future__ import annotations

import logging
from datetime import timedelta

import pendulum
from airflow.sdk import TriggerRule, dag, get_current_context, task

# Heavy libraries (pandas, sklearn) are imported inside tasks so the
# dag-processor can parse this file in milliseconds.
log = logging.getLogger(__name__)

RUN_PREFIX = "retrain"
CANDIDATES = {
    "random_forest": "Model A",
    "hist_gb": "Model B",
}


def _run_id() -> str:
    return get_current_context()["run_id"]


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Merge new data, train RF + HGB in parallel, gate-promote the best.",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 12, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,  # two concurrent promotions could race on artifacts/champion/
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": timedelta(seconds=30),
    },
    tags=["propval", "training", "champion-challenger"],
    doc_md=__doc__,
)
def retrain_and_promote_pipeline():
    # ------------------------------------------------------------------
    # 1. Ingestion
    # ------------------------------------------------------------------
    @task
    def merge_training_data() -> dict:
        """Concatenate baseline_train.csv + new_batch.csv into this run's workspace."""
        import pandas as pd

        from include.ml import registry as reg

        reg.prune_run_dirs(RUN_PREFIX, keep=3)
        workdir = reg.run_dir(RUN_PREFIX, _run_id())

        baseline = pd.read_csv(reg.BASELINE_TRAIN)
        new_batch = pd.read_csv(reg.NEW_BATCH)
        merged = pd.concat([baseline, new_batch], ignore_index=True)

        merged_path = workdir / "merged_raw.csv"
        merged.to_csv(merged_path, index=False)
        log.info(
            "Merged %d baseline + %d new rows -> %d rows at %s",
            len(baseline), len(new_batch), len(merged), merged_path,
        )
        return {
            "merged_path": str(merged_path),
            "baseline_rows": len(baseline),
            "new_batch_rows": len(new_batch),
            "merged_rows": len(merged),
        }

    # ------------------------------------------------------------------
    # 2. Validation (schema, nulls, dtypes, domain ranges)
    # ------------------------------------------------------------------
    @task
    def validate_training_table(merged: dict) -> dict:
        """Fail the run loudly if the training table is not fit for training."""
        from pathlib import Path

        import pandas as pd

        from include.ml.preprocess import FEATURE_COLUMNS, TARGET_COLUMN, validate_dataframe

        df = pd.read_csv(merged["merged_path"])
        expected = FEATURE_COLUMNS + [TARGET_COLUMN]

        # validate_dataframe raises ValueError on: empty frame, missing columns,
        # any nulls, non-numeric dtypes, or out-of-range feature values.
        validate_dataframe(df, require_target=True)
        null_total = int(df[expected].isnull().sum().sum())

        validated = df[expected]  # fixed column order for every consumer
        validated_path = Path(merged["merged_path"]).with_name("train_validated.csv")
        validated.to_csv(validated_path, index=False)
        log.info(
            "Validation passed: %d rows, %d/%d required columns present, %d nulls",
            len(validated), len(expected), len(expected), null_total,
        )
        return {
            "train_path": str(validated_path),
            "rows": int(len(validated)),
            "columns_checked": len(expected),
            "null_count": null_total,
            "target_mean": round(float(validated[TARGET_COLUMN].mean()), 4),
        }

    # ------------------------------------------------------------------
    # 3. Parallel candidate training (two independent tasks)
    # ------------------------------------------------------------------
    def _train(model_name: str, train_info: dict) -> dict:
        from include.ml import registry as reg
        from include.ml.train import train_model

        out = reg.run_dir(RUN_PREFIX, _run_id()) / f"candidate_{model_name}.joblib"
        summary = train_model(
            data_path=train_info["train_path"],
            output_path=out,
            model_name=model_name,
            random_state=42,
        )
        log.info("%s summary: %s", CANDIDATES[model_name], summary)
        return summary

    @task
    def train_random_forest(train_info: dict) -> dict:
        """Model A — RandomForestRegressor Pipeline (random_state=42)."""
        return _train("random_forest", train_info)

    @task
    def train_hist_gb(train_info: dict) -> dict:
        """Model B — HistGradientBoostingRegressor Pipeline (random_state=42)."""
        return _train("hist_gb", train_info)

    # ------------------------------------------------------------------
    # 4. Held-out evaluation (one task per candidate, still parallel)
    # ------------------------------------------------------------------
    @task
    def evaluate_candidate(trained: dict) -> dict:
        """Score a candidate on eval_holdout.csv -> {family, rmse, mae, r2, path}."""
        from include.ml import registry as reg
        from include.ml.evaluate import evaluate_candidate as score

        metrics = score(trained["model_path"], reg.EVAL_HOLDOUT)
        result = {**trained, **metrics}
        log.info(
            "%s (%s) holdout -> RMSE %.4f | MAE %.4f | R2 %.4f",
            CANDIDATES[trained["model_name"]], trained["model_family"],
            metrics["rmse"], metrics["mae"], metrics["r2"],
        )
        return result

    # ------------------------------------------------------------------
    # 5. Champion vs challenger branch
    # ------------------------------------------------------------------
    @task.branch
    def decide_promotion(rf_eval: dict, hgb_eval: dict) -> str:
        """Pick the best challenger by R2 and apply the promotion gate.

        Pushes the full comparison under XCom key 'comparison' so both branch
        targets and the summary read a single, consistent record.
        """
        from include.ml import registry as reg

        champion = reg.read_champion_metrics()
        best = max((rf_eval, hgb_eval), key=lambda e: e["r2"])
        promote, reason = reg.promotion_decision(champion["r2"], best["r2"])

        comparison = {
            "champion": {
                k: champion.get(k)
                for k in ("model_version", "model_family", "rmse", "mae", "r2")
            },
            "candidates": [
                {k: e[k] for k in ("model_name", "model_family", "model_path",
                                   "rmse", "mae", "r2", "eval_rows", "fit_seconds", "train_rows")}
                for e in (rf_eval, hgb_eval)
            ],
            "best_challenger": best["model_name"],
            "delta_r2": round(best["r2"] - champion["r2"], 4),
            "gate": {"min_r2": reg.PROMOTION_MIN_R2, "min_delta_r2": reg.PROMOTION_MIN_DELTA_R2},
            "promote": promote,
            "reason": reason,
        }
        get_current_context()["ti"].xcom_push(key="comparison", value=comparison)

        log.info(
            "Champion v%s %s R2=%.4f | best challenger %s R2=%.4f | dR2=%+.4f -> %s (%s)",
            champion["model_version"], champion["model_family"], champion["r2"],
            best["model_family"], best["r2"], comparison["delta_r2"],
            "PROMOTE" if promote else "KEEP", reason,
        )
        return "promote_challenger" if promote else "keep_current_champion"

    def _comparison() -> dict:
        ti = get_current_context()["ti"]
        return ti.xcom_pull(task_ids="decide_promotion", key="comparison")

    @task
    def promote_challenger() -> dict:
        """Archive the old champion, install the winner, write bumped metrics.json."""
        from pathlib import Path

        from include.ml import registry as reg
        from include.ml.preprocess import FEATURE_COLUMNS

        comparison = _comparison()
        run_id = _run_id()
        winner = next(c for c in comparison["candidates"]
                      if c["model_name"] == comparison["best_challenger"])

        current = reg.read_champion_metrics()
        if current.get("promoted_by_run") == run_id:
            # A retry after a successful swap: the work is already done.
            log.info("Champion v%s already installed by this run; nothing to do.",
                     current["model_version"])
            return {"action": "promoted", "new_version": current["model_version"],
                    "previous_version": current.get("previous_version"), "idempotent_retry": True}

        old_version = current["model_version"]
        new_version = reg.bump_major(old_version)
        archive_path = reg.archive_champion()

        now = reg.utc_now()
        new_metrics = {
            "model_version": new_version,
            "model_family": winner["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "rmse": winner["rmse"],
            "mae": winner["mae"],
            "r2": winner["r2"],
            "eval_rows": winner["eval_rows"],
            "train_rows": winner["train_rows"],
            "random_state": 42,
            "trained_at": now,
            "promoted_at": now,
            "previous_version": old_version,
            "previous_r2": comparison["champion"]["r2"],
            "delta_r2": comparison["delta_r2"],
            "promoted_by_run": run_id,
        }
        reg.install_champion(Path(winner["model_path"]), new_metrics)

        log.info(
            "PROMOTED %s: v%s -> v%s (R2 %.4f -> %.4f). Old champion archived to %s",
            winner["model_family"], old_version, new_version,
            comparison["champion"]["r2"], winner["r2"], archive_path,
        )
        return {
            "action": "promoted",
            "previous_version": old_version,
            "new_version": new_version,
            "archive_path": str(archive_path),
            "model_family": winner["model_family"],
        }

    @task
    def keep_current_champion() -> dict:
        """Log why the incumbent stays; artifacts/champion/ is not touched."""
        comparison = _comparison()
        champ = comparison["champion"]
        for cand in comparison["candidates"]:
            log.info(
                "  %-32s R2 %.4f (dR2 vs champion %+.4f)",
                cand["model_family"], cand["r2"], cand["r2"] - champ["r2"],
            )
        log.info(
            "KEEPING champion v%s (%s, R2 %.4f). Reason: %s",
            champ["model_version"], champ["model_family"], champ["r2"], comparison["reason"],
        )
        return {
            "action": "kept",
            "current_version": champ["model_version"],
            "reason": comparison["reason"],
        }

    # ------------------------------------------------------------------
    # 6. Join
    # ------------------------------------------------------------------
    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(train_info: dict) -> dict:
        """Runs after whichever branch executed; writes the Table 1 report JSON."""
        from include.ml import registry as reg

        ti = get_current_context()["ti"]
        run_id = _run_id()
        comparison = _comparison()
        outcome = (
            ti.xcom_pull(task_ids="promote_challenger")
            or ti.xcom_pull(task_ids="keep_current_champion")
        )
        champion_now = reg.read_champion_metrics()

        report = {
            "run_id": run_id,
            "generated_at": reg.utc_now(),
            "train_rows": train_info["rows"],
            "champion_before": comparison["champion"],
            "candidates": comparison["candidates"],
            "best_challenger": comparison["best_challenger"],
            "delta_r2": comparison["delta_r2"],
            "decision": "promoted" if comparison["promote"] else "kept",
            "reason": comparison["reason"],
            "outcome": outcome,
            "champion_after": {
                k: champion_now.get(k) for k in ("model_version", "model_family", "r2")
            },
        }
        report_path = reg.REPORTS_DIR / f"retrain_{reg.safe_run_id(run_id)}.json"
        reg.atomic_write_json(report_path, report)

        log.info("================ RETRAIN SUMMARY (%s) ================", run_id)
        log.info("%-34s %8s %8s %8s", "model", "RMSE", "MAE", "R2")
        champ = comparison["champion"]
        log.info("%-34s %8.4f %8.4f %8.4f", f"champion v{champ['model_version']} "
                 f"({champ['model_family']})", champ["rmse"], champ["mae"], champ["r2"])
        for c in comparison["candidates"]:
            log.info("%-34s %8.4f %8.4f %8.4f", c["model_family"], c["rmse"], c["mae"], c["r2"])
        log.info("Decision: %s — %s", report["decision"].upper(), report["reason"])
        log.info("Active champion: v%s (%s)", champion_now["model_version"],
                 champion_now["model_family"])
        log.info("Report written to %s", report_path)
        return {"decision": report["decision"], "report_path": str(report_path),
                "active_version": champion_now["model_version"]}

    # ------------------------------------------------------------------
    # Wiring
    # ------------------------------------------------------------------
    merged = merge_training_data()
    train_info = validate_training_table(merged)

    rf_eval = evaluate_candidate.override(task_id="evaluate_random_forest")(
        train_random_forest(train_info)
    )
    hgb_eval = evaluate_candidate.override(task_id="evaluate_hist_gb")(
        train_hist_gb(train_info)
    )

    branch = decide_promotion(rf_eval, hgb_eval)
    promoted = promote_challenger()
    kept = keep_current_champion()
    summary = log_pipeline_summary(train_info)

    branch >> [promoted, kept] >> summary


retrain_and_promote_pipeline()
