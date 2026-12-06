"""Structural tests for the PropVal DAGs. Run inside Astro with: astro dev pytest"""

import pytest
from airflow.models import DagBag

from include.ml.registry import bump_major, promotion_decision, safe_run_id


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder="dags", include_examples=False)


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}


@pytest.mark.parametrize(
    "dag_id, schedule",
    [("retrain_and_promote_pipeline", "@daily"), ("batch_scoring_pipeline", "0 */6 * * *")],
)
def test_schedule_retries_catchup(dagbag, dag_id, schedule):
    dag = dagbag.get_dag(dag_id)
    assert dag is not None
    assert dag.catchup is False
    assert dag.schedule == schedule
    assert all(t.retries == 2 for t in dag.tasks)


def test_retrain_topology(dagbag):
    dag = dagbag.get_dag("retrain_and_promote_pipeline")
    branch = dag.get_task("decide_promotion")
    assert branch.downstream_task_ids == {"promote_challenger", "keep_current_champion"}
    # the two trainers are siblings (parallel), not chained
    assert "train_hist_gb" not in dag.get_task("train_random_forest").downstream_task_ids
    assert dag.get_task("log_pipeline_summary").trigger_rule == "none_failed_min_one_success"


def test_batch_fan_out(dagbag):
    dag = dagbag.get_dag("batch_scoring_pipeline")
    assert dag.get_task("run_batch_inference").downstream_task_ids == {
        "save_batch_predictions", "compute_monitoring_stats"
    }


def test_promotion_gate():
    assert promotion_decision(0.6165, 0.8604)[0] is True
    assert promotion_decision(0.8604, 0.8604)[0] is False   # no lift
    assert promotion_decision(0.70, 0.7790)[0] is False     # below 0.78 floor
    assert promotion_decision(0.80, 0.8049)[0] is False     # lift 0.0049 < 0.005
    assert promotion_decision(0.80, 0.8050)[0] is True      # lift exactly 0.005


def test_helpers():
    assert bump_major("1.0.0") == "2.0.0"
    assert bump_major("2.3.1") == "3.0.0"
    assert ":" not in safe_run_id("manual__2026-12-06T12:00:00+00:00")
