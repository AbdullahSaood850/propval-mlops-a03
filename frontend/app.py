"""
PropVal Analytics — slim frontend card (Streamlit, port 8501).

Talks to the FastAPI backend over HTTP only (API_BASE_URL). It never imports
joblib or touches model files: every number on screen comes from the API.

    streamlit run frontend/app.py --server.port 8501
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT_S = 90.0  # generous: SageMaker serverless cold starts can take a while

# (label, help text, default, step, format)
FEATURE_INPUTS = {
    "MedInc": ("Median income (×$10k)", "Must be > 0 and ≤ 20", 8.3252, 0.1, "%.4f"),
    "HouseAge": ("Median house age (yrs)", "0 – 100", 41.0, 1.0, "%.1f"),
    "AveRooms": ("Avg rooms / household", "> 0", 6.9841, 0.1, "%.4f"),
    "AveBedrms": ("Avg bedrooms / household", "> 0", 1.0238, 0.05, "%.4f"),
    "Population": ("Block population", "> 0", 322.0, 10.0, "%.0f"),
    "AveOccup": ("Avg occupants / household", "> 0", 2.5556, 0.1, "%.4f"),
    "Latitude": ("Latitude", "32.0 – 42.5 (California)", 37.88, 0.01, "%.2f"),
    "Longitude": ("Longitude", "-125.0 – -114.0 (California)", -122.23, 0.01, "%.2f"),
}

# Presets make the four manual tests one click each.
PRESETS = {
    "Berkeley hills (high value)": {},
    "Central Valley (modest)": {
        "MedInc": 2.5625, "HouseAge": 18.0, "AveRooms": 5.2, "AveBedrms": 1.08,
        "Population": 1450.0, "AveOccup": 3.4, "Latitude": 36.75, "Longitude": -119.78,
    },
    "INVALID: MedInc = 0, latitude in Oregon": {"MedInc": 0.0, "Latitude": 45.0},
}


# --------------------------------------------------------------- API helpers
def call_api(method: str, path: str, payload: Any = None) -> tuple[int | None, Any]:
    """Return (status_code, json_body). status None = backend unreachable."""
    try:
        resp = httpx.request(method, f"{API_BASE_URL}{path}", json=payload, timeout=TIMEOUT_S)
    except httpx.HTTPError as exc:
        return None, {"detail": f"Cannot reach API at {API_BASE_URL}: {exc}"}
    try:
        return resp.status_code, resp.json()
    except ValueError:
        return resp.status_code, {"detail": resp.text}


def show_validation_errors(body: dict) -> None:
    """Render FastAPI's 422 payload as a readable field/reason table."""
    rows = []
    for err in body.get("detail", []):
        loc = [str(p) for p in err.get("loc", []) if p != "body"]
        rows.append({
            "field": ".".join(loc) or "(request)",
            "reason": err.get("msg", ""),
            "submitted value": str(err.get("input", ""))[:40],
        })
    st.error(f"422 Unprocessable Entity — FastAPI rejected {len(rows)} field(s).")
    st.table(rows)


def apply_preset(name: str) -> None:
    values = {k: v[2] for k, v in FEATURE_INPUTS.items()} | PRESETS[name]
    for key, value in values.items():
        st.session_state[key] = float(value)


# ---------------------------------------------------------------------- page
st.set_page_config(page_title="PropVal Valuation Card", page_icon="🏠", layout="wide")
st.title("🏠 PropVal Analytics — Valuation Card")

status, health = call_api("GET", "/health")
if status == 200:
    st.caption(f"Connected to `{API_BASE_URL}` · champion **v{health['model_version']}** loaded")
else:
    st.error(health.get("detail", f"API unhealthy (HTTP {status})"))

for key, spec in FEATURE_INPUTS.items():
    st.session_state.setdefault(key, spec[2])

left, right = st.columns([3, 2], gap="large")

# ----------------------------------------------------------- prediction form
with left:
    st.subheader("Property features")
    preset = st.selectbox("Load a preset", list(PRESETS), index=0)
    st.button("Apply preset", on_click=apply_preset, args=(preset,))

    with st.form("predict_form"):
        cols = st.columns(2)
        # No min/max on the widgets on purpose: validation is the API's job,
        # and the invalid-input manual test needs to reach FastAPI.
        for i, (key, (label, help_text, _, step, fmt)) in enumerate(FEATURE_INPUTS.items()):
            cols[i % 2].number_input(f"{label} · `{key}`", key=key, step=step,
                                     format=fmt, help=help_text)
        submitted = st.form_submit_button("Predict", type="primary", width="stretch")

    if submitted:
        payload = {key: st.session_state[key] for key in FEATURE_INPUTS}
        code, body = call_api("POST", "/predict", payload)
        if code == 200:
            value = body["predicted_median_value"]
            m1, m2, m3 = st.columns(3)
            m1.metric("Predicted median value", f"${value * 100_000:,.0f}",
                      help=f"Raw model output: {value} (×$100k)")
            m2.metric("model_version", body["model_version"])
            m3.metric("latency_ms", f"{body['latency_ms']:.2f}")
            st.caption(f"inference_source: `{body['inference_source']}`")
        elif code == 422:
            show_validation_errors(body)
        else:
            st.error(f"HTTP {code}: {body.get('detail')}")

# ------------------------------------------------------- stats + reload card
with right:
    st.subheader("Model & Batch Stats")
    st.button("↻ Refresh stats")  # any click reruns the script and refetches

    code_i, info = call_api("GET", "/model/info")
    code_s, stats = call_api("GET", "/stats")

    with st.container(border=True):
        if code_i == 200:
            st.markdown(f"**Champion v{info['model_version']}** · {info['model_family']}")
            a, b, c = st.columns(3)
            a.metric("R²", f"{info['r2']:.4f}")
            b.metric("RMSE", f"{info['rmse']:.4f}")
            c.metric("MAE", f"{info['mae']:.4f}")
            st.caption(f"Promoted: {info.get('promoted_at')} · loaded: {info['loaded_at']} · "
                       f"mode: {info['inference_mode']}")
        else:
            st.warning(f"/model/info unavailable (HTTP {code_i})")

    with st.container(border=True):
        st.markdown("**Live serving (since API startup)**")
        if code_s == 200:
            srv = stats["serving"]
            a, b = st.columns(2)
            a.metric("Predictions served", srv["total_predictions"],
                     help=f"{srv['total_requests']} requests")
            lat = srv["mean_latency_ms"]
            b.metric("Mean latency (ms)", f"{lat:.2f}" if lat is not None else "—")
        else:
            st.warning(f"/stats unavailable (HTTP {code_s})")

    with st.container(border=True):
        st.markdown("**Latest Airflow batch scoring**")
        batch = stats.get("batch_scoring") if code_s == 200 else None
        if batch:
            a, b, c = st.columns(3)
            a.metric("Records", f"{batch['record_count']:,}")
            b.metric("Mean pred.", f"{batch['mean_prediction']:.3f}")
            c.metric("Extreme", batch["extreme_prediction_count"])
            st.caption(f"range {batch['min_prediction']:.3f} – {batch['max_prediction']:.3f} · "
                       f"model v{batch['model_version']} · {batch['generated_at']}")
        else:
            st.info("No batch_stats.json yet — run the batch_scoring_pipeline DAG.")

    st.subheader("Champion management")
    if st.button("Reload Champion Model", width="stretch"):
        code_r, body = call_api("POST", "/model/reload")
        if code_r == 200:
            verb = "Swapped" if body["changed"] else "Reloaded (unchanged)"
            st.success(f"{verb}: v{body['previous_version']} → v{body['new_version']} "
                       f"at {body['reloaded_at']}")
        else:
            st.error(f"Reload failed (HTTP {code_r}): {body.get('detail')}")
