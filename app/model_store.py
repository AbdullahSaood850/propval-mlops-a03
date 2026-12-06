"""
Thread-safe holder for the champion model plus the two inference backends.

Concurrency model
-----------------
FastAPI runs sync endpoints in a thread pool, so /predict calls can overlap
with /model/reload. The model and its metadata are published together as one
immutable `ChampionSnapshot`; readers grab the current snapshot reference
(an atomic pointer read) and use it for the whole request, so a request never
mixes model A with metadata B. Reloads are serialized by a lock and do the
slow disk read *before* swapping, so predictions are never blocked by I/O.
"""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import pandas as pd

from app.config import Settings
from app.schemas import FEATURE_NAMES, SAMPLE_RECORD

log = logging.getLogger("propval.model")


class ModelUnavailableError(RuntimeError):
    """Champion artifacts are missing or unreadable."""


class InferenceBackendError(RuntimeError):
    """The remote (SageMaker) backend failed."""


@dataclass(frozen=True)
class ChampionSnapshot:
    model: Any
    metadata: Dict[str, Any]
    loaded_at: str

    @property
    def version(self) -> str:
        return str(self.metadata["model_version"])


def _read_snapshot(model_path: Path, metadata_path: Path) -> ChampionSnapshot:
    missing = [str(p) for p in (model_path, metadata_path) if not p.exists()]
    if missing:
        raise ModelUnavailableError(
            f"Champion artifact(s) not found: {missing}. Generate them with the "
            "prerequisite scripts or the Airflow retrain DAG (see README)."
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in ("model_version", "model_family", "rmse", "mae", "r2"):
        if key not in metadata:
            raise ModelUnavailableError(f"{metadata_path} is missing required key '{key}'")
    model = joblib.load(model_path)
    # Warm-up: the first predict() pays one-off costs (OpenMP thread pool,
    # pandas/sklearn code paths, ~0.5 s for HGB). Paying it here keeps it off
    # the first user request and doubles as a smoke test of the artifact.
    model.predict(pd.DataFrame([SAMPLE_RECORD], columns=FEATURE_NAMES))
    return ChampionSnapshot(
        model=model,
        metadata=metadata,
        loaded_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


class ModelStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._snapshot: ChampionSnapshot | None = None
        self._reload_lock = threading.Lock()
        self._sm_client = None  # created lazily, only in sagemaker mode

    # ---------------------------------------------------------------- state
    @property
    def snapshot(self) -> ChampionSnapshot:
        snap = self._snapshot
        if snap is None:
            raise ModelUnavailableError("Model is not loaded")
        return snap

    @property
    def is_loaded(self) -> bool:
        return self._snapshot is not None

    def load(self) -> ChampionSnapshot:
        """Initial load at startup; raises ModelUnavailableError on failure."""
        with self._reload_lock:
            self._snapshot = _read_snapshot(
                self._settings.model_path, self._settings.metadata_path
            )
        snap = self._snapshot
        log.info(
            "Loaded champion v%s (%s) from %s",
            snap.version, snap.metadata["model_family"], self._settings.model_path,
        )
        return snap

    def reload(self) -> Tuple[str | None, ChampionSnapshot]:
        """Hot-swap from disk. On failure the current model keeps serving."""
        with self._reload_lock:
            previous = self._snapshot.version if self._snapshot else None
            fresh = _read_snapshot(self._settings.model_path, self._settings.metadata_path)
            self._snapshot = fresh  # single reference assignment = atomic swap
        log.info("Reloaded champion: v%s -> v%s", previous, fresh.version)
        return previous, fresh

    # ------------------------------------------------------------ inference
    def predict(self, records: Sequence[Dict[str, float]]) -> Tuple[List[float], str, str]:
        """Return (predictions, model_version, inference_source)."""
        snap = self.snapshot
        if self._settings.inference_mode == "sagemaker":
            try:
                preds, remote_version = self._predict_sagemaker(records)
                return preds, remote_version or snap.version, "sagemaker"
            except InferenceBackendError:
                if not self._settings.sagemaker_fallback_local:
                    raise
                log.warning("SageMaker failed; SAGEMAKER_FALLBACK_LOCAL=true -> local model")
                return self._predict_local(snap, records), snap.version, "local-fallback"
        return self._predict_local(snap, records), snap.version, "local"

    @staticmethod
    def _predict_local(snap: ChampionSnapshot, records: Sequence[Dict[str, float]]) -> List[float]:
        frame = pd.DataFrame(list(records), columns=FEATURE_NAMES)
        return [round(float(p), 4) for p in snap.model.predict(frame)]

    def _predict_sagemaker(
        self, records: Sequence[Dict[str, float]]
    ) -> Tuple[List[float], str | None]:
        """Invoke the serverless endpoint (contract: aws/sagemaker_train.py)."""
        import boto3  # imported lazily: local mode never touches AWS
        from botocore.config import Config
        from botocore.exceptions import BotoCoreError, ClientError

        if self._sm_client is None:
            self._sm_client = boto3.client(
                "sagemaker-runtime",
                region_name=self._settings.aws_region,
                # Serverless cold starts can take several seconds; be patient
                # but bounded, and let botocore retry throttling.
                config=Config(connect_timeout=5, read_timeout=60,
                              retries={"max_attempts": 3, "mode": "standard"}),
            )
        try:
            response = self._sm_client.invoke_endpoint(
                EndpointName=self._settings.sagemaker_endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=json.dumps({"instances": list(records)}),
            )
            body = json.loads(response["Body"].read())
        except (BotoCoreError, ClientError, ValueError) as exc:
            raise InferenceBackendError(f"SageMaker invoke_endpoint failed: {exc}") from exc

        preds = body.get("predictions")
        if not isinstance(preds, list) or len(preds) != len(records):
            raise InferenceBackendError(f"Unexpected SageMaker response: {body}")
        return [round(float(p), 4) for p in preds], body.get("model_version")
