"""
Service configuration, read once from environment variables.

A local `.env` file (copied from `.env.example`) is loaded if present; real
environment variables always win, so Docker `-e` flags and EC2 settings
override it. No secrets live here: on EC2, AWS credentials come from the
attached IAM instance role via boto3's default credential chain.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(override=False)

VALID_MODES = ("local", "sagemaker")


def _env_bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    model_path: Path
    metadata_path: Path
    batch_stats_path: Path
    prediction_log_path: Path
    api_host: str
    api_port: int
    inference_mode: str
    sagemaker_endpoint_name: str | None
    aws_region: str | None
    sagemaker_fallback_local: bool

    @classmethod
    def from_env(cls) -> "Settings":
        mode = os.getenv("INFERENCE_MODE", "local").strip().lower()
        if mode not in VALID_MODES:
            raise ValueError(f"INFERENCE_MODE must be one of {VALID_MODES}, got {mode!r}")
        settings = cls(
            model_path=Path(os.getenv("MODEL_PATH", "artifacts/champion/model.joblib")),
            metadata_path=Path(os.getenv("METADATA_PATH", "artifacts/champion/metrics.json")),
            batch_stats_path=Path(os.getenv("BATCH_STATS_PATH", "artifacts/batch_stats.json")),
            prediction_log_path=Path(
                os.getenv("PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl")
            ),
            api_host=os.getenv("API_HOST", "0.0.0.0"),
            api_port=int(os.getenv("API_PORT", "8000")),
            inference_mode=mode,
            sagemaker_endpoint_name=os.getenv("SAGEMAKER_ENDPOINT_NAME") or None,
            aws_region=os.getenv("AWS_REGION") or None,
            sagemaker_fallback_local=_env_bool("SAGEMAKER_FALLBACK_LOCAL", False),
        )
        if mode == "sagemaker" and not (settings.sagemaker_endpoint_name and settings.aws_region):
            raise ValueError(
                "INFERENCE_MODE=sagemaker requires SAGEMAKER_ENDPOINT_NAME and AWS_REGION"
            )
        return settings
