"""
Pydantic v2 request/response contracts for the PropVal API.

Field names match the California Housing feature names exactly. Bounds mirror
include/ml/preprocess.py::FEATURE_BOUNDS (the API image deliberately does not
import the training package, so the numbers are restated here). Anything
missing, unknown, non-numeric or out of range -> HTTP 422.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field

FEATURE_NAMES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]

# First row of fetch_california_housing (the PDF's sample payload generator).
SAMPLE_RECORD = {
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.984127,
    "AveBedrms": 1.02381,
    "Population": 322.0,
    "AveOccup": 2.555556,
    "Latitude": 37.88,
    "Longitude": -122.23,
}


class HousingFeatures(BaseModel):
    """One California census block group."""

    model_config = ConfigDict(
        extra="forbid",  # typos like "medinc" are rejected, not silently ignored
        json_schema_extra={"examples": [SAMPLE_RECORD]},
    )

    MedInc: Annotated[float, Field(gt=0, le=20, description="Median income (tens of $1,000s)")]
    HouseAge: Annotated[float, Field(ge=0, le=100, description="Median house age (years)")]
    AveRooms: Annotated[float, Field(gt=0, le=200, description="Average rooms per household")]
    AveBedrms: Annotated[float, Field(gt=0, le=50, description="Average bedrooms per household")]
    Population: Annotated[float, Field(gt=0, le=50_000, description="Block group population")]
    AveOccup: Annotated[float, Field(gt=0, le=2_000, description="Average household occupants")]
    Latitude: Annotated[float, Field(ge=32.0, le=42.5, description="Latitude (California)")]
    Longitude: Annotated[float, Field(ge=-125.0, le=-114.0, description="Longitude (California)")]


class BatchPredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [{"records": [SAMPLE_RECORD, SAMPLE_RECORD]}]},
    )

    records: List[HousingFeatures] = Field(min_length=1, max_length=50)


# ---------------------------------------------------------------- responses
class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: Optional[str]


class PredictionResponse(BaseModel):
    """Exact /predict contract from the assignment spec — four keys, no more."""

    predicted_median_value: float
    model_version: str
    latency_ms: float
    inference_source: str


class BatchSummary(BaseModel):
    count: int
    mean: float
    min: float
    max: float


class BatchPredictionResponse(BaseModel):
    predictions: List[float]
    summary: BatchSummary
    model_version: str
    latency_ms: float
    inference_source: str


class ModelInfoResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())  # allow "model_*" field names

    model_version: str
    model_family: str
    feature_names: List[str]
    rmse: float
    mae: float
    r2: float
    promoted_at: Optional[str]
    trained_at: Optional[str]
    previous_version: Optional[str] = None
    loaded_at: str
    inference_mode: str


class ServingStats(BaseModel):
    total_predictions: int
    total_requests: int
    mean_latency_ms: Optional[float]
    since: str
    source: str


class StatsResponse(BaseModel):
    serving: ServingStats
    batch_scoring: Optional[Dict[str, Any]]


class ReloadResponse(BaseModel):
    status: str
    previous_version: Optional[str]
    new_version: str
    changed: bool
    reloaded_at: str
