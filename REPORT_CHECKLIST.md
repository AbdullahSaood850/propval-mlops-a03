# Report checklist — MLOps_A03_RollNumber.pdf

**Rules from the brief:** put the public GitHub link on page 1. Use one section per milestone, with
task numbers as headings and screenshots in task order. **Terminal screenshots must show the
command and its output. AWS Console screenshots must show the resource name, region and status.**
Take your own screenshots; identical screenshots across submissions score zero.

---

## Milestone 1 — Workflow Orchestration (40)

### Task 1 — Retraining & champion–challenger DAG
- [ ] **1a** DAG 1 **Graph** view of a *promotion* run: the two parallel lanes
      (`train_random_forest` / `train_hist_gb` → `evaluate_*`), `decide_promotion` branching, with
      `promote_challenger` green and `keep_current_champion` skipped, and the join `log_pipeline_summary`.
- [ ] **1b** DAG 1 **Grid** view showing at least one *promoted* run and one *kept* run.
- [ ] **1c** XCom tab of `decide_promotion`: `return_value` plus the `comparison` dict.
- [ ] **1d** XCom of `evaluate_hist_gb` (metrics dict with only paths and numbers, no DataFrames).
- [ ] **1e** Log of `log_pipeline_summary` (summary table + decision), or of `keep_current_champion` (reason).
- [ ] **1f** Terminal: `Get-Content artifacts\champion\metrics.json` (v2.0.0) and `dir artifacts\archive`.

### Task 2 — Batch scoring DAG + failure recovery
- [ ] **2a** DAG 2 **Graph** view: `run_batch_inference` fanning out to `save_batch_predictions` and `compute_monitoring_stats`.
- [ ] **2b** Terminal: `Rename-Item … incoming_scoring.csv.bak` + trigger command.
- [ ] **2c** `check_inputs_and_model` **logs** showing the `FileNotFoundError` on attempts 1, 2 and 3 (attempt selector visible).
- [ ] **2d** DAG 2 **Grid**: the failed run (red), then the recovery run (green).
- [ ] **2e** Terminal: `Get-Content artifacts\batch_stats.json` and `dir artifacts\predictions`.

### Table 1 — Model candidate evaluation and promotion benchmark
(fill from `python scripts/make_table1.py`)

| Model | RMSE | MAE | R² | Promotion Decision |
|---|---|---|---|---|
| Champion v1.0 (Ridge Baseline) | | | | Baseline Champion |
| Model A (RandomForestRegressor) | | | | |
| Model B (HistGradientBoostingRegressor) | | | | |

---

## Milestone 2 — FastAPI serving and frontend (30)

### Task 3 — FastAPI inference service
- [ ] **3a** Terminal: `uvicorn app.main:app --host 0.0.0.0 --port 8000` with startup logs ("Loaded champion v2.0.0", "Application startup complete").
- [ ] **3b** Browser: Swagger UI at `http://127.0.0.1:8000/docs` listing all 6 endpoints.
- [ ] **3c** (Recommended) Swagger "Try it out" on `/predict` showing the 4-key response.
- [ ] **3d** (Recommended) Live reload: terminal showing `/model/reload` with `previous_version` ≠ `new_version`, and `/model/info` updated without a restart.
- [ ] **3e** (Recommended) Terminal: `Get-Content artifacts\prediction_log.jsonl -Tail 5` (the audit log).

### Task 4 — Slim frontend (Streamlit and FastAPI terminals both visible)
- [ ] **4a** Valid prediction: value, `model_version` and `latency_ms` shown.
- [ ] **4b** Invalid input (preset "INVALID…"): the red 422 message and the field/reason table.
- [ ] **4c** Stats card before and after predictions: the "Predictions served" counter goes up; the Airflow batch summary is visible.
- [ ] **4d** "Reload Champion Model" clicked: green confirmation `vX → vY`.

### Task 5 — Local hosting, client, container
- [ ] **5a** Terminal: `python client/test_client.py` showing 9/9 PASS.
- [ ] **5b** Terminal: `docker build -t propval-api:2.0.0 .` (end of output) and `docker run …`.
- [ ] **5c** Terminal: the container serving `/predict` (curl or test client against port 8000), plus `docker ps` showing `(healthy)`.

### Table 2 — FastAPI endpoint verification matrix
(fill from `python client/test_client.py --markdown`)

| Endpoint | Method | Test Case Description | Expected Status | Actual Status | Latency (ms) |
|---|---|---|---|---|---|
| /health | GET | Server readiness and active model verification | 200 OK | | |
| /predict | POST | Valid single property input record | 200 OK | | |
| /predict | POST | Invalid feature value (MedInc <= 0 or missing key) | 422 Unprocessable | | |
| /predict/batch | POST | Valid multi-record property payload (>= 3 items) | 200 OK | | |
| /model/info | GET | Fetch champion model metadata and R² metric | 200 OK | | |
| /stats | GET | Retrieve serving statistics and Airflow summary | 200 OK | | |
| /model/reload | POST | Trigger hot reload of updated champion artifact | 200 OK | | |

---

## Milestone 3 — AWS Free Tier (30)
Region **ap-south-1 (Mumbai)** must be visible in every console screenshot. Steps: `aws/AWS_GUIDE.md`.

### Task 6 — SageMaker AI
- [ ] **6a** Training jobs → `propval-hgb-…`: **Completed**, S3 model artifact (`model.tar.gz`) path, `eval:r2` metric.
- [ ] **6b** Endpoints → `propval-hgb-serverless`: **InService**; endpoint config showing **Serverless, 2048 MB, max concurrency 2**.
- [ ] **6c** Terminal: `python aws/invoke_endpoint.py --region ap-south-1 --endpoint propval-hgb-serverless` with the command and predictions.

### Task 7 — EC2
- [ ] **7a** Instance summary: `propval-api`, **t3.micro**, Ubuntu 24.04, **Running**, public IP, IAM role `propval-ec2-role`.
- [ ] **7b** Security group `propval-api-sg` inbound rules: **22 from your IP/32**, **8000 from 0.0.0.0/0**.
- [ ] **7c** SSH terminal: `docker ps` (container Up) and `docker logs propval-api | tail` showing `mode=sagemaker`.
- [ ] **7d** Browser: `http://<EC2_IP>:8000/docs`.
- [ ] **7e** Laptop: `python client/test_client.py --base-url http://<EC2_IP>:8000` with 9/9 PASS and `src=sagemaker`.

### Task 8 — Lambda, teardown, analysis
- [ ] **8a** PowerShell: curl to the Function URL with a **valid** body (200, `api_response` + `proxy.round_trip_ms`).
- [ ] **8b** PowerShell: curl with an **invalid** body (missing `Longitude`), returning **400** and the error message.
- [ ] **8c** Lambda config: Function URL (auth NONE), env `EC2_API_URL`, runtime Python 3.13.
- [ ] **8d** CloudWatch log stream with the JSON log lines (status 200 and 400, `round_trip_ms`).
- [ ] **8e** Teardown: SageMaker Endpoints list **empty**; EC2 instance **Terminated/Stopped**; Lambda URL/function gone.
- [ ] **8f** CloudShell: `teardown.py` verification output ("none" everywhere).

### Table 3 — End-to-end latency and behavioural comparison

| Deployment Path | Cold/First Request Latency (ms) | Warm Request Latency (ms) | Observed Behavior |
|---|---|---|---|
| Local FastAPI | | | |
| EC2 FastAPI (Local Mode) | | | |
| EC2 FastAPI -> SageMaker Serverless | | | |
| Lambda Function URL -> EC2 | | | |

### Written analysis (max 150 words, from your own measurements)
- (a) Local FastAPI vs SageMaker Serverless from EC2: latency, cold starts, scaling.
- (b) Why Lambda suits a lightweight validation/proxy layer rather than heavy sklearn workloads.
