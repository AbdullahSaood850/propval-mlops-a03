"""
Measure cold (first) vs warm request latency for one deployment path (Table 3).

Each run sends 1 "cold" request followed by N warm requests to a /predict-style
URL from THIS machine, prints a summary, and appends it to a results JSON so the
four paths can be rendered together as the Table 3 Markdown.

    # 1. Local FastAPI (start uvicorn fresh first so the first call is truly first)
    python scripts/measure_latency.py --label "Local FastAPI" --url http://127.0.0.1:8000/predict
    # 2. EC2, container running with INFERENCE_MODE=local (restart it first)
    python scripts/measure_latency.py --label "EC2 FastAPI (Local Mode)" --url http://<EC2_IP>:8000/predict
    # 3. EC2 with INFERENCE_MODE=sagemaker (endpoint idle >= 15 min -> real cold start)
    python scripts/measure_latency.py --label "EC2 FastAPI -> SageMaker Serverless" --url http://<EC2_IP>:8000/predict
    # 4. Lambda Function URL (first call after deploying / changing config = cold)
    python scripts/measure_latency.py --label "Lambda Function URL -> EC2" --url https://<id>.lambda-url.ap-south-1.on.aws/
    # Render everything measured so far
    python scripts/measure_latency.py --table

"Cold" = the first request of a run, which pays whatever is not warm yet
(TCP/TLS connect, container or serverless spin-up, first-call init). Warm
statistics come from the following requests over a kept-alive connection.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

RESULTS = Path(__file__).resolve().parents[1] / "artifacts" / "latency_results.json"
PAYLOAD = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
           "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}
ORDER = ["Local FastAPI", "EC2 FastAPI (Local Mode)",
         "EC2 FastAPI -> SageMaker Serverless", "Lambda Function URL -> EC2"]


def timed_post(client: httpx.Client, url: str) -> tuple[float, int, dict]:
    started = time.perf_counter()
    resp = client.post(url, json=PAYLOAD)
    elapsed = (time.perf_counter() - started) * 1000
    try:
        body = resp.json()
    except ValueError:
        body = {}
    return elapsed, resp.status_code, body


def describe(body: dict) -> dict:
    """Pull server-side details from either the API or the Lambda envelope."""
    api = body.get("api_response", body)
    out = {
        "inference_source": api.get("inference_source"),
        "model_version": api.get("model_version"),
        "server_latency_ms": api.get("latency_ms"),
    }
    if "proxy" in body:
        out["lambda_to_ec2_ms"] = body["proxy"].get("round_trip_ms")
    return out


def measure(label: str, url: str, warm: int, timeout: float) -> dict:
    with httpx.Client(timeout=timeout) as client:
        cold_ms, cold_status, cold_body = timed_post(client, url)
        warm_runs = [timed_post(client, url) for _ in range(warm)]

    warm_ms = [ms for ms, status, _ in warm_runs if status == 200]
    failures = [status for _, status, _ in warm_runs if status != 200]
    result = {
        "label": label,
        "url": url,
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "cold_ms": round(cold_ms, 1),
        "cold_status": cold_status,
        "cold_details": describe(cold_body),
        "warm_count": len(warm_ms),
        "warm_median_ms": round(statistics.median(warm_ms), 1) if warm_ms else None,
        "warm_mean_ms": round(statistics.fmean(warm_ms), 1) if warm_ms else None,
        "warm_min_ms": round(min(warm_ms), 1) if warm_ms else None,
        "warm_max_ms": round(max(warm_ms), 1) if warm_ms else None,
        "warm_failures": failures,
        "warm_details": describe(warm_runs[-1][2]) if warm_runs else {},
    }
    return result


def save(result: dict) -> None:
    data = json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}
    data[result["label"]] = result
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(data, indent=2), encoding="utf-8")


def print_result(r: dict) -> None:
    print(f"\n{r['label']}  ->  {r['url']}")
    print(f"  cold/first : {r['cold_ms']:>9.1f} ms  (HTTP {r['cold_status']})  {r['cold_details']}")
    if r["warm_median_ms"] is not None:
        print(f"  warm x{r['warm_count']:<3}: median {r['warm_median_ms']:.1f} ms | mean "
              f"{r['warm_mean_ms']:.1f} | min {r['warm_min_ms']:.1f} | max {r['warm_max_ms']:.1f}")
        print(f"  warm detail: {r['warm_details']}")
    if r["warm_failures"]:
        print(f"  WARNING: non-200 warm responses: {r['warm_failures']}")


def print_table() -> None:
    if not RESULTS.exists():
        print("No measurements yet.")
        return
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    print("| Deployment Path | Cold/First Request Latency (ms) | Warm Request Latency (ms) "
          "| Observed Behavior |")
    print("|---|---|---|---|")
    for label in ORDER + [k for k in data if k not in ORDER]:
        r = data.get(label)
        if not r:
            print(f"| {label} | | | |")
            continue
        warm = f"{r['warm_median_ms']:.1f} (median of {r['warm_count']})" \
            if r["warm_median_ms"] is not None else "n/a"
        src = r["warm_details"].get("inference_source") or r["cold_details"].get("inference_source")
        print(f"| {label} | {r['cold_ms']:.1f} | {warm} | source={src}; *add your observation* |")


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description="Cold vs warm latency for one deployment path.")
    p.add_argument("--label", choices=ORDER, help="Which Table 3 row this run measures.")
    p.add_argument("--url", help="Full URL that accepts the /predict JSON body.")
    p.add_argument("--warm", type=int, default=10, help="Number of warm requests (default 10).")
    p.add_argument("--timeout", type=float, default=90.0)
    p.add_argument("--table", action="store_true", help="Print Table 3 from saved results.")
    args = p.parse_args()

    if args.table:
        print_table()
        return 0
    if not (args.label and args.url):
        p.error("--label and --url are required (or use --table)")
    try:
        result = measure(args.label, args.url, args.warm, args.timeout)
    except httpx.HTTPError as exc:
        # Nothing is saved on failure, so an earlier good result is never overwritten.
        print(f"Could not reach {args.url}: {type(exc).__name__}: {exc}")
        print("Is the server running / the URL complete? (local: start uvicorn first; "
              "Lambda: paste the real Function URL; EC2: `docker ps` on the instance)")
        return 2
    save(result)
    print_result(result)
    print(f"\nSaved to {RESULTS}")
    return 0 if result["cold_status"] == 200 and not result["warm_failures"] else 1


if __name__ == "__main__":
    sys.exit(main())
