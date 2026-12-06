"""
PropVal Analytics — AWS Lambda validation proxy (Python 3.13, stdlib only)
==========================================================================
Function URL (auth NONE) -> validate the 8 housing features -> forward to the
FastAPI service on EC2 (<EC2_API_URL>/predict) -> return the API's answer plus
proxy timing. No third-party packages, so no deployment layer is needed.

Environment variables
    EC2_API_URL         e.g. http://13.234.xx.xx:8000      (required)
    UPSTREAM_TIMEOUT_S  seconds to wait for EC2 (default 25; SageMaker cold
                        starts behind EC2 can take a while)

Status codes returned to the caller
    200  forwarded and the API answered 200
    400  body is not JSON / not an object / missing feature keys
    405  method other than POST
    4xx  passed through from FastAPI (e.g. 422 for out-of-range values)
    502  EC2 unreachable or returned non-JSON
    500  EC2_API_URL not configured
Every invocation writes one JSON log line to CloudWatch Logs.
"""

import base64
import json
import os
import time
import urllib.error
import urllib.request

REQUIRED_FEATURES = (
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude",
)


def _response(status, payload):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(payload),
    }


def _log(**fields):
    # print() goes to the function's CloudWatch log stream; one JSON object per
    # line keeps the logs searchable with CloudWatch Logs Insights.
    print(json.dumps({"service": "propval-lambda-proxy", **fields}))


def _parse_body(event):
    """Return (record, error_message). Handles Function URL base64 bodies."""
    raw = event.get("body")
    if raw is None:
        return None, "Request body is empty; send a JSON object with the 8 housing features."
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode("utf-8")
    try:
        record = json.loads(raw)
    except (ValueError, TypeError):
        return None, "Request body is not valid JSON."
    if not isinstance(record, dict):
        return None, "Request body must be a JSON object, not a list or scalar."
    missing = [k for k in REQUIRED_FEATURES if k not in record]
    if missing:
        return None, f"Missing required feature(s): {', '.join(missing)}."
    return record, None


def lambda_handler(event, context):
    request_id = getattr(context, "aws_request_id", "local")
    method = event.get("requestContext", {}).get("http", {}).get("method", "POST")
    if method != "POST":
        _log(request_id=request_id, status=405, method=method)
        return _response(405, {"error": "Use POST with a JSON body."})

    base_url = os.environ.get("EC2_API_URL", "").rstrip("/")
    if not base_url:
        _log(request_id=request_id, status=500, error="EC2_API_URL not set")
        return _response(500, {"error": "Proxy misconfigured: EC2_API_URL is not set."})

    record, error = _parse_body(event)
    if error:
        _log(request_id=request_id, status=400, error=error)
        return _response(400, {
            "error": error,
            "required_features": list(REQUIRED_FEATURES),
        })

    # Forward only the 8 contract fields (FastAPI rejects unknown keys).
    forward = {k: record[k] for k in REQUIRED_FEATURES}
    upstream = f"{base_url}/predict"
    req = urllib.request.Request(
        upstream,
        data=json.dumps(forward).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    timeout = float(os.environ.get("UPSTREAM_TIMEOUT_S", "25"))

    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status, raw = resp.status, resp.read()
    except urllib.error.HTTPError as exc:  # FastAPI answered with 4xx/5xx
        status, raw = exc.code, exc.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        round_trip_ms = round((time.perf_counter() - started) * 1000, 2)
        _log(request_id=request_id, status=502, upstream=upstream,
             round_trip_ms=round_trip_ms, error=str(exc))
        return _response(502, {"error": f"EC2 API unreachable: {exc}",
                               "upstream_url": upstream, "round_trip_ms": round_trip_ms})
    round_trip_ms = round((time.perf_counter() - started) * 1000, 2)

    try:
        api_body = json.loads(raw)
    except ValueError:
        _log(request_id=request_id, status=502, upstream_status=status,
             round_trip_ms=round_trip_ms, error="non-JSON upstream response")
        return _response(502, {"error": "EC2 API returned a non-JSON response.",
                               "upstream_status": status})

    _log(request_id=request_id, status=status, upstream=upstream,
         round_trip_ms=round_trip_ms,
         model_version=api_body.get("model_version") if isinstance(api_body, dict) else None,
         inference_source=api_body.get("inference_source") if isinstance(api_body, dict) else None)

    return _response(status, {
        "proxy": {
            "via": "aws-lambda",
            "request_id": request_id,
            "upstream_url": upstream,
            "upstream_status": status,
            "round_trip_ms": round_trip_ms,
        },
        "api_response": api_body,
    })
