"""
PropVal Analytics — FastAPI inference service
=============================================
Serves the Airflow-promoted champion (artifacts/champion/) over HTTP.

    uvicorn app.main:app --host 0.0.0.0 --port 8000      # local
    python -m app.main                                    # same, honours API_HOST/API_PORT

Endpoints: GET /health, POST /predict, POST /predict/batch, GET /model/info,
GET /stats, POST /model/reload  (interactive docs at /docs).
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from app import __version__
from app.config import Settings
from app.model_store import InferenceBackendError, ModelStore, ModelUnavailableError
from app.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchSummary,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictionResponse,
    ReloadResponse,
    ServingStats,
    StatsResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-8s %(name)s | %(message)s",
)
log = logging.getLogger("propval.api")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# Audit log (JSONL). Appends happen in BackgroundTasks after the response is
# sent; a lock keeps concurrent appends from interleaving within a line.
# ---------------------------------------------------------------------------
class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def append(self, entry: Dict[str, Any]) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(entry, separators=(",", ":")) + "\n"
            with self._lock, self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError as exc:  # logging must never break serving
            log.error("Could not write audit log %s: %s", self.path, exc)

    def summarize_since(self, since: datetime) -> ServingStats:
        """Count predictions and mean request latency logged since `since`."""
        total_predictions = total_requests = 0
        latencies: list[float] = []
        if self.path.exists():
            with self._lock, self.path.open("r", encoding="utf-8") as fh:
                lines = fh.readlines()
            for raw in lines:
                try:
                    entry = json.loads(raw)
                    if datetime.fromisoformat(entry["timestamp"]) < since:
                        continue
                except (ValueError, KeyError):
                    continue  # skip partial/corrupt lines rather than failing /stats
                total_requests += 1
                total_predictions += int(entry.get("batch_size", 1))
                latencies.append(float(entry["latency_ms"]))
        return ServingStats(
            total_predictions=total_predictions,
            total_requests=total_requests,
            mean_latency_ms=round(statistics.fmean(latencies), 3) if latencies else None,
            since=since.isoformat(timespec="seconds"),
            source=str(self.path),
        )


# ---------------------------------------------------------------------------
# Lifespan: load once, fail fast
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings.from_env()
    store = ModelStore(settings)
    try:
        store.load()
    except ModelUnavailableError as exc:
        log.critical("STARTUP ABORTED - %s", exc)
        raise  # uvicorn reports "Application startup failed" and exits non-zero

    app.state.settings = settings
    app.state.store = store
    app.state.audit = AuditLog(settings.prediction_log_path)
    app.state.started_at = _utc_now()
    log.info(
        "PropVal API ready | mode=%s | model=%s | log=%s",
        settings.inference_mode, settings.model_path, settings.prediction_log_path,
    )
    yield
    log.info("PropVal API shutting down")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    version=__version__,
    description=(
        "Serves the Airflow-promoted champion model for California census block "
        "groups. Predictions are median house values in units of $100,000."
    ),
    lifespan=lifespan,
)


@app.exception_handler(InferenceBackendError)
async def backend_error_handler(_: Request, exc: InferenceBackendError):
    log.error("%s", exc)
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(ModelUnavailableError)
async def model_unavailable_handler(_: Request, exc: ModelUnavailableError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def _store(request: Request) -> ModelStore:
    return request.app.state.store


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health(request: Request) -> HealthResponse:
    store = _store(request)
    return HealthResponse(
        status="ok",
        model_loaded=store.is_loaded,
        model_version=store.snapshot.version if store.is_loaded else None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(
    features: HousingFeatures, request: Request, background: BackgroundTasks
) -> PredictionResponse:
    started = time.perf_counter()
    preds, version, source = _store(request).predict([features.model_dump()])
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    background.add_task(
        request.app.state.audit.append,
        {
            "timestamp": _utc_now().isoformat(),
            "endpoint": "/predict",
            "model_version": version,
            "inference_source": source,
            "latency_ms": latency_ms,
            "prediction": preds[0],
        },
    )
    return PredictionResponse(
        predicted_median_value=preds[0],
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(
    payload: BatchPredictionRequest, request: Request, background: BackgroundTasks
) -> BatchPredictionResponse:
    started = time.perf_counter()
    records = [r.model_dump() for r in payload.records]
    preds, version, source = _store(request).predict(records)
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    summary = BatchSummary(
        count=len(preds),
        mean=round(statistics.fmean(preds), 4),
        min=min(preds),
        max=max(preds),
    )
    background.add_task(
        request.app.state.audit.append,
        {
            "timestamp": _utc_now().isoformat(),
            "endpoint": "/predict/batch",
            "model_version": version,
            "inference_source": source,
            "latency_ms": latency_ms,
            "batch_size": len(preds),
        },
    )
    return BatchPredictionResponse(
        predictions=preds,
        summary=summary,
        model_version=version,
        latency_ms=latency_ms,
        inference_source=source,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info(request: Request) -> ModelInfoResponse:
    snap = _store(request).snapshot
    meta = snap.metadata
    return ModelInfoResponse(
        model_version=snap.version,
        model_family=meta["model_family"],
        feature_names=meta.get("feature_names", []),
        rmse=meta["rmse"],
        mae=meta["mae"],
        r2=meta["r2"],
        # v1.0.0 was never "promoted"; its trained_at is its effective start.
        promoted_at=meta.get("promoted_at") or meta.get("trained_at"),
        trained_at=meta.get("trained_at"),
        previous_version=meta.get("previous_version"),
        loaded_at=snap.loaded_at,
        inference_mode=request.app.state.settings.inference_mode,
    )


@app.get("/stats", response_model=StatsResponse, tags=["ops"])
def stats(request: Request) -> StatsResponse:
    state = request.app.state
    batch_stats = None
    path: Path = state.settings.batch_stats_path
    if path.exists():
        try:
            batch_stats = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("Unreadable %s: %s", path, exc)
    return StatsResponse(
        serving=state.audit.summarize_since(state.started_at),
        batch_scoring=batch_stats,
    )


@app.post("/model/reload", response_model=ReloadResponse, tags=["model"])
def reload_model(request: Request) -> ReloadResponse:
    try:
        previous, fresh = _store(request).reload()
    except ModelUnavailableError as exc:
        # The previously loaded model keeps serving.
        raise HTTPException(status_code=503, detail=f"Reload failed, old model kept: {exc}")
    return ReloadResponse(
        status="reloaded",
        previous_version=previous,
        new_version=fresh.version,
        changed=previous != fresh.version,
        reloaded_at=fresh.loaded_at,
    )


if __name__ == "__main__":
    import uvicorn

    cfg = Settings.from_env()
    uvicorn.run("app.main:app", host=cfg.api_host, port=cfg.api_port)
