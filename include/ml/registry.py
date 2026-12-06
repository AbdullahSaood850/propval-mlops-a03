"""
PropVal Analytics — File-based Model Registry
=============================================
A tiny "registry" built on the artifacts/ folder, shared by both Airflow DAGs:

    artifacts/
    ├── champion/          model.joblib + metrics.json   (what FastAPI serves)
    ├── archive/v<ver>/    retired champions, one folder per version
    ├── runs/<run>/        per-DAG-run scratch space (validated table, candidates)
    ├── predictions/       batch_<run_id>.csv from DAG 2
    ├── reports/           retrain_<run_id>.json summaries (feeds Table 1)
    └── batch_stats.json   latest DAG 2 monitoring summary (feeds GET /stats)

Everything here is pure Python + stdlib so the gate logic is easy to unit-test
and the DAG files stay focused on orchestration.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

# Project root: /usr/local/airflow inside Astro, the repo root on the host.
# PROPVAL_ROOT lets you point the code elsewhere without editing it.
PROJECT_ROOT = Path(os.environ.get("PROPVAL_ROOT", Path(__file__).resolve().parents[2]))

DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
CHAMPION_MODEL = CHAMPION_DIR / "model.joblib"
CHAMPION_METRICS = CHAMPION_DIR / "metrics.json"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
RUNS_DIR = ARTIFACTS_DIR / "runs"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
REPORTS_DIR = ARTIFACTS_DIR / "reports"
BATCH_STATS = ARTIFACTS_DIR / "batch_stats.json"

BASELINE_TRAIN = DATA_DIR / "baseline_train.csv"
NEW_BATCH = DATA_DIR / "new_batch.csv"
EVAL_HOLDOUT = DATA_DIR / "eval_holdout.csv"
INCOMING_SCORING = DATA_DIR / "incoming_scoring.csv"

# Promotion gate (assignment spec): absolute quality floor AND a minimum lift
# over the incumbent, so noise-level "improvements" never churn the champion.
PROMOTION_MIN_R2 = 0.78
PROMOTION_MIN_DELTA_R2 = 0.005

REQUIRED_METRIC_KEYS = ("model_version", "model_family", "rmse", "mae", "r2")


# --------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------
def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_run_id(run_id: str) -> str:
    """Make an Airflow run_id filename-safe on Windows and Linux.

    'manual__2026-12-06T12:00:00.123+00:00' -> 'manual__2026-12-06T12-00-00.123_00-00'
    """
    cleaned = run_id.replace(":", "-").replace("+", "_")
    return re.sub(r"[^A-Za-z0-9._-]", "_", cleaned)


def run_dir(prefix: str, run_id: str) -> Path:
    """Per-run scratch directory, e.g. artifacts/runs/retrain__manual__.../"""
    path = RUNS_DIR / f"{prefix}__{safe_run_id(run_id)}"
    path.mkdir(parents=True, exist_ok=True)
    return path


def prune_run_dirs(prefix: str, keep: int = 3) -> list[str]:
    """Delete all but the newest `keep` scratch dirs for a DAG (bounded disk use)."""
    if not RUNS_DIR.exists():
        return []
    dirs = sorted(
        (p for p in RUNS_DIR.glob(f"{prefix}__*") if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    removed = []
    for old in dirs[keep:]:
        shutil.rmtree(old, ignore_errors=True)
        removed.append(old.name)
    return removed


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> Path:
    """Write JSON via temp file + os.replace so readers (FastAPI) never see a
    half-written file, even while Airflow is mid-promotion."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    os.replace(tmp, path)
    return path


def atomic_copy(src: Path, dst: Path) -> Path:
    """Copy src -> dst atomically (copy to a sibling temp file, then rename)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.", suffix=".tmp")
    os.close(fd)
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)
    return dst


# --------------------------------------------------------------------------
# Champion metadata, versioning and the promotion gate
# --------------------------------------------------------------------------
def read_champion_metrics(path: Path = CHAMPION_METRICS) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Champion metrics not found at {path}")
    metrics = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED_METRIC_KEYS if k not in metrics]
    if missing:
        raise ValueError(f"Champion metrics.json is missing keys: {missing}")
    return metrics


def bump_major(version: str) -> str:
    """Semantic-version bump for a newly promoted champion: 1.0.0 -> 2.0.0.

    A champion swap can change model family and prediction behaviour, which is
    a breaking change for consumers — hence MAJOR, not MINOR.
    """
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version.strip())
    if not match:
        raise ValueError(f"Not a MAJOR.MINOR.PATCH version: {version!r}")
    return f"{int(match.group(1)) + 1}.0.0"


def promotion_decision(champion_r2: float, challenger_r2: float) -> Tuple[bool, str]:
    """Apply the two-part gate. Returns (promote?, human-readable reason)."""
    delta = round(challenger_r2 - champion_r2, 4)
    if challenger_r2 < PROMOTION_MIN_R2:
        return False, (
            f"best challenger R2 {challenger_r2:.4f} is below the quality floor "
            f"{PROMOTION_MIN_R2:.2f}"
        )
    if delta < PROMOTION_MIN_DELTA_R2:
        return False, (
            f"lift dR2={delta:+.4f} over champion R2 {champion_r2:.4f} is below the "
            f"required +{PROMOTION_MIN_DELTA_R2:.3f}"
        )
    return True, (
        f"challenger R2 {challenger_r2:.4f} >= {PROMOTION_MIN_R2:.2f} and "
        f"dR2={delta:+.4f} >= +{PROMOTION_MIN_DELTA_R2:.3f}"
    )


def archive_champion() -> Path:
    """Copy the current champion into artifacts/archive/v<version>/.

    Idempotent for task retries: if that version is already archived with a
    matching metrics.json we leave it untouched, so a retry that happens after
    the champion was already swapped can never overwrite the archived original.
    """
    current = read_champion_metrics()
    target = ARCHIVE_DIR / f"v{current['model_version']}"
    archived_metrics = target / "metrics.json"
    if archived_metrics.exists():
        if json.loads(archived_metrics.read_text(encoding="utf-8")).get(
            "model_version"
        ) == current["model_version"]:
            return target
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CHAMPION_MODEL, target / "model.joblib")
    atomic_write_json(archived_metrics, {**current, "archived_at": utc_now()})
    return target


def install_champion(candidate_model: Path, metrics: Dict[str, Any]) -> None:
    """Swap in a new champion: model first, metrics.json last.

    FastAPI's /model/reload reads both files; writing metrics last means the
    advertised version only changes once the new model bytes are in place.
    """
    atomic_copy(candidate_model, CHAMPION_MODEL)
    atomic_write_json(CHAMPION_METRICS, metrics)
