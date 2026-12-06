"""In-process API tests (host venv): .\\.venv\\Scripts\\python -m pytest tests/api -q

Uses a temporary copy of the champion so reload tests never touch artifacts/.
Kept outside tests/dags because the Airflow image has no FastAPI installed.
"""

import json
import shutil
from pathlib import Path

import pytest

# Skipped inside `astro dev pytest`: the Airflow image doesn't contain app/.
pytest.importorskip("app.main")
from fastapi.testclient import TestClient  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CHAMPION = REPO / "artifacts" / "champion"
SAMPLE = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
          "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}

pytestmark = pytest.mark.skipif(not (CHAMPION / "model.joblib").exists(),
                                reason="champion artifacts not generated yet")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    champ = tmp_path / "champion"
    shutil.copytree(CHAMPION, champ)
    monkeypatch.setenv("MODEL_PATH", str(champ / "model.joblib"))
    monkeypatch.setenv("METADATA_PATH", str(champ / "metrics.json"))
    monkeypatch.setenv("BATCH_STATS_PATH", str(tmp_path / "batch_stats.json"))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "log.jsonl"))
    monkeypatch.setenv("INFERENCE_MODE", "local")
    from app.main import app
    with TestClient(app) as c:
        c.champ_dir = champ
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_predict_contract(client):
    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == 200
    assert set(r.json()) == {"predicted_median_value", "model_version", "latency_ms",
                             "inference_source"}
    assert r.json()["inference_source"] == "local"


@pytest.mark.parametrize("mutation", [
    {"MedInc": 0}, {"HouseAge": -1}, {"Latitude": 45.0}, {"Longitude": -100.0},
    {"Population": 0}, {"unexpected": 1},
])
def test_predict_rejects_bad_input(client, mutation):
    assert client.post("/predict", json={**SAMPLE, **mutation}).status_code == 422


def test_predict_rejects_missing_key(client):
    payload = {k: v for k, v in SAMPLE.items() if k != "AveRooms"}
    assert client.post("/predict", json=payload).status_code == 422


def test_batch_bounds_and_summary(client):
    ok = client.post("/predict/batch", json={"records": [SAMPLE] * 3}).json()
    assert ok["summary"]["count"] == 3 and len(ok["predictions"]) == 3
    assert client.post("/predict/batch", json={"records": []}).status_code == 422
    assert client.post("/predict/batch", json={"records": [SAMPLE] * 51}).status_code == 422


def test_stats_counts_audit_log(client):
    client.post("/predict", json=SAMPLE)
    client.post("/predict/batch", json={"records": [SAMPLE] * 4})
    serving = client.get("/stats").json()["serving"]
    assert serving["total_predictions"] == 5 and serving["total_requests"] == 2


def test_reload_swaps_version(client):
    meta_path = client.champ_dir / "metrics.json"
    meta = json.loads(meta_path.read_text())
    old = meta["model_version"]
    meta_path.write_text(json.dumps({**meta, "model_version": "9.9.9"}))
    body = client.post("/model/reload").json()
    assert body == {**body, "previous_version": old, "new_version": "9.9.9", "changed": True}
    assert client.get("/model/info").json()["model_version"] == "9.9.9"


class _FakeSageMakerRuntime:
    """Stands in for boto3's sagemaker-runtime client (contract of aws/sagemaker_train.py)."""

    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def invoke_endpoint(self, **kwargs):
        import io
        from botocore.exceptions import ClientError
        self.calls.append(kwargs)
        if self.fail:
            raise ClientError({"Error": {"Code": "ValidationError", "Message": "boom"}},
                              "InvokeEndpoint")
        n = len(json.loads(kwargs["Body"])["instances"])
        body = {"predictions": [1.2345] * n, "model_version": "2.0.0-sm"}
        return {"Body": io.BytesIO(json.dumps(body).encode())}


@pytest.mark.parametrize("fallback, fail, expected", [
    ("false", False, (200, "sagemaker")),
    ("false", True, (502, None)),
    ("true", True, (200, "local-fallback")),
])
def test_sagemaker_mode(client, monkeypatch, fallback, fail, expected):
    import dataclasses
    store = client.app.state.store
    store._settings = dataclasses.replace(
        store._settings, inference_mode="sagemaker", sagemaker_endpoint_name="ep",
        aws_region="ap-south-1", sagemaker_fallback_local=fallback == "true")
    fake = _FakeSageMakerRuntime(fail=fail)
    store._sm_client = fake

    r = client.post("/predict", json=SAMPLE)
    assert r.status_code == expected[0]
    if expected[1]:
        assert r.json()["inference_source"] == expected[1]
    assert fake.calls and fake.calls[0]["EndpointName"] == "ep"
