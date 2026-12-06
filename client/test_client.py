"""
PropVal API — automated endpoint verification client.

Runs the Table 2 test matrix against any deployment and exits non-zero if a
single check fails, so it doubles as a smoke test for local, Docker and EC2.

    python client/test_client.py                                   # local (default)
    python client/test_client.py --base-url http://<EC2_IP>:8000   # cloud
    python client/test_client.py --markdown                        # + Table 2 markdown

Latency column = client-side round trip (network + server). For /predict and
/predict/batch the server-side inference time (`latency_ms` field) is shown too.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import httpx

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

# Three realistic block groups: Berkeley hills, Central Valley, Los Angeles.
VALID_RECORDS = [
    {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
     "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23},
    {"MedInc": 2.5625, "HouseAge": 18.0, "AveRooms": 5.2, "AveBedrms": 1.08,
     "Population": 1450.0, "AveOccup": 3.4, "Latitude": 36.75, "Longitude": -119.78},
    {"MedInc": 4.1, "HouseAge": 35.0, "AveRooms": 4.6, "AveBedrms": 1.05,
     "Population": 2100.0, "AveOccup": 2.9, "Latitude": 34.05, "Longitude": -118.25},
]
INVALID_RECORD = {**VALID_RECORDS[0], "MedInc": -1.0}  # violates MedInc > 0

PREDICT_KEYS = {"predicted_median_value", "model_version", "latency_ms", "inference_source"}


@dataclass
class Result:
    endpoint: str
    method: str
    description: str
    expected: int
    actual: Optional[int]
    latency_ms: float
    passed: bool
    detail: str


def run_check(
    client: httpx.Client,
    method: str,
    endpoint: str,
    description: str,
    expected: int,
    payload: Any = None,
    validate: Optional[Callable[[dict], str]] = None,
) -> Result:
    """Send one request; pass = expected status AND (optional) body validation."""
    started = time.perf_counter()
    try:
        resp = client.request(method, endpoint, json=payload)
    except httpx.HTTPError as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return Result(endpoint, method, description, expected, None, elapsed, False,
                      f"request error: {exc.__class__.__name__}: {exc}")
    elapsed = (time.perf_counter() - started) * 1000

    detail, ok = "", resp.status_code == expected
    try:
        body = resp.json()
    except ValueError:
        body = {}
    if ok and validate:
        problem = validate(body)
        ok, detail = (problem == "", problem or "")
    if ok and not detail:
        detail = summarize(endpoint, body, resp.status_code)
    elif not ok and not detail:
        detail = f"unexpected status; body={str(body)[:160]}"
    return Result(endpoint, method, description, expected, resp.status_code, elapsed, ok, detail)


def summarize(endpoint: str, body: dict, status: int) -> str:
    if endpoint == "/health":
        return f"model_version={body.get('model_version')}"
    if endpoint == "/predict" and status == 200:
        return (f"value={body['predicted_median_value']} v{body['model_version']} "
                f"server={body['latency_ms']}ms src={body['inference_source']}")
    if endpoint == "/predict" and status == 422:
        errs = body.get("detail", [])
        if errs:
            return f"422 on {'.'.join(map(str, errs[0].get('loc', [])))}: {errs[0].get('msg')}"
    if endpoint == "/predict/batch":
        s = body.get("summary", {})
        return f"count={s.get('count')} mean={s.get('mean')} server={body.get('latency_ms')}ms"
    if endpoint == "/model/info":
        return f"{body.get('model_family')} v{body.get('model_version')} R2={body.get('r2')}"
    if endpoint == "/stats":
        srv = body.get("serving", {})
        batch = body.get("batch_scoring") or {}
        return (f"served={srv.get('total_predictions')} mean_lat={srv.get('mean_latency_ms')}ms "
                f"batch_records={batch.get('record_count', 'n/a')}")
    if endpoint == "/model/reload":
        return f"{body.get('previous_version')} -> {body.get('new_version')}"
    return ""


# ------------------------------------------------------------- validators
def v_health(b: dict) -> str:
    if b.get("status") != "ok" or b.get("model_loaded") is not True:
        return f"unhealthy: {b}"
    return ""


def v_predict(b: dict) -> str:
    if set(b) != PREDICT_KEYS:
        return f"response keys {sorted(b)} != {sorted(PREDICT_KEYS)}"
    if not 0 < b["predicted_median_value"] < 10:
        return f"implausible prediction {b['predicted_median_value']}"
    return ""


def v_422(b: dict) -> str:
    return "" if b.get("detail") else "422 without validation detail"


def v_batch(n: int) -> Callable[[dict], str]:
    def check(b: dict) -> str:
        preds, s = b.get("predictions", []), b.get("summary", {})
        if len(preds) != n or s.get("count") != n:
            return f"expected {n} predictions, got {len(preds)}"
        if not s.get("min") <= s.get("mean") <= s.get("max"):
            return f"inconsistent summary {s}"
        return ""
    return check


def v_info(b: dict) -> str:
    missing = [k for k in ("model_version", "model_family", "feature_names",
                           "rmse", "mae", "r2", "promoted_at") if k not in b]
    if missing:
        return f"missing keys {missing}"
    return "" if b["feature_names"] == FEATURES else "feature_names mismatch"


def v_stats(b: dict) -> str:
    return "" if "serving" in b and "batch_scoring" in b else f"missing sections: {list(b)}"


def v_reload(b: dict) -> str:
    return "" if b.get("status") == "reloaded" and b.get("new_version") else f"bad reload: {b}"


# ------------------------------------------------------------------ output
def print_table(results: list[Result], base_url: str) -> None:
    print(f"\nPropVal API verification against {base_url}\n")
    header = f"{'#':>2}  {'RESULT':<6} {'METHOD':<6} {'ENDPOINT':<15} {'EXP':>4} {'GOT':>4} {'LATENCY':>10}  DETAIL"
    print(header)
    print("-" * max(len(header), 100))
    for i, r in enumerate(results, 1):
        status = "PASS" if r.passed else "FAIL"
        got = r.actual if r.actual is not None else "ERR"
        print(f"{i:>2}  {status:<6} {r.method:<6} {r.endpoint:<15} {r.expected:>4} {got!s:>4} "
              f"{r.latency_ms:>8.1f}ms  {r.detail}")
    passed = sum(r.passed for r in results)
    print("-" * max(len(header), 100))
    print(f"{passed}/{len(results)} checks passed")


def print_markdown(results: list[Result]) -> None:
    reasons = {200: "200 OK", 422: "422 Unprocessable"}
    print("\n| Endpoint | Method | Test Case Description | Expected Status | Actual Status | Latency (ms) |")
    print("|---|---|---|---|---|---|")
    for r in results:
        actual = reasons.get(r.actual, str(r.actual)) if r.actual else "ERROR"
        print(f"| `{r.endpoint}` | {r.method} | {r.description} | {reasons[r.expected]} | "
              f"{actual} | {r.latency_ms:.1f} |")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify every PropVal API endpoint.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000",
                        help="API root (default: http://127.0.0.1:8000)")
    parser.add_argument("--timeout", type=float, default=90.0,
                        help="Per-request timeout in seconds (SageMaker cold starts are slow).")
    parser.add_argument("--markdown", action="store_true", help="Also print Table 2 as Markdown.")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    with httpx.Client(base_url=base, timeout=args.timeout) as client:
        results = [
            run_check(client, "GET", "/health", "Server readiness and active model verification",
                      200, validate=v_health),
            run_check(client, "GET", "/model/info", "Fetch champion model metadata and R² metric",
                      200, validate=v_info),
        ]
        for i, rec in enumerate(VALID_RECORDS, 1):
            results.append(run_check(client, "POST", "/predict",
                                     f"Valid single property input record #{i}", 200, rec, v_predict))
        results.append(run_check(client, "POST", "/predict",
                                 "Invalid feature value (MedInc <= 0)", 422, INVALID_RECORD, v_422))
        results.append(run_check(client, "POST", "/predict/batch",
                                 f"Valid multi-record property payload ({len(VALID_RECORDS)} items)",
                                 200, {"records": VALID_RECORDS}, v_batch(len(VALID_RECORDS))))
        time.sleep(0.3)  # let the background audit-log writes land before /stats
        results.append(run_check(client, "GET", "/stats",
                                 "Retrieve serving statistics and Airflow summary", 200,
                                 validate=v_stats))
        results.append(run_check(client, "POST", "/model/reload",
                                 "Trigger hot reload of updated champion artifact", 200,
                                 validate=v_reload))

    sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles default to cp1252
    print_table(results, base)
    if args.markdown:
        print_markdown(results)
    return 0 if all(r.passed for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
