# PropVal Analytics — End-to-End ML Pipeline (MLOps Assignment 03)

Automated California house-value estimation built as one layered system:

| Layer | Tech | What it does |
|---|---|---|
| 1. Orchestration | Apache Airflow 3.4 on Astro Runtime 3.4-1 | Daily retraining with champion/challenger promotion; 6-hourly batch scoring + monitoring stats |
| 2. Serving | FastAPI + Streamlit | Champion model API (6 endpoints, hot reload, audit log) and a slim web card |
| 3. Cloud | SageMaker AI, EC2, Lambda (Free Tier) | Serverless endpoint, containerised API on EC2, Lambda validation proxy |

Dataset: `sklearn.datasets.fetch_california_housing` (20,640 rows, 8 features, target `MedHouseVal` in $100k).
Every split and model uses `random_state=42`.

---

## Repository layout

```
dags/                      retrain_and_promote_pipeline.py, batch_scoring_pipeline.py
include/ml/                load_data, preprocess, train, evaluate, registry (file-based model registry)
app/                       FastAPI service: main.py, schemas.py, config.py, model_store.py
frontend/app.py            Streamlit card (HTTP only — never loads the model)
client/test_client.py      automated endpoint verification (Table 2)
aws/                       sagemaker_train.py, lambda_function.py            (Milestone 3)
scripts/                   make_table1.py, reset_baseline.ps1
tests/dags, tests/api      DAG structure tests (Astro) and API tests (host)
Dockerfile                 lean FastAPI image (python:3.12.16-slim-trixie, non-root)
Dockerfile.astro           Airflow image (Astro Runtime) — see "Why two Dockerfiles"
docker-compose.override.yml  mounts data/ and artifacts/ into the Airflow containers
requirements.txt           shared ML core (Airflow + API + host)
requirements-api.txt       + FastAPI/uvicorn/boto3 (Docker image)
requirements-dev.txt       + Streamlit/pytest (local development)
```

### Why two Dockerfiles and three requirements files
* The assignment reserves the root `Dockerfile` for the FastAPI image, but Astro builds from
  the root `Dockerfile` by default. Airflow's image therefore lives in `Dockerfile.astro`, is
  built explicitly and started with `astro dev start --image-name …` (supported by Astro CLI).
* `requirements.txt` pins the libraries that **train and load** the model (numpy, pandas,
  scipy, scikit-learn, joblib). Airflow, the API image and the host all install exactly
  these versions, so a `model.joblib` pickled by Airflow (Python 3.14) unpickles cleanly in
  FastAPI (Python 3.12) and on the host (Python 3.11+). numpy is pinned to 2.4.4 because it is
  the newest release with wheels for all three Python versions.

---

## Prerequisites

* Windows 10/11 with **Docker Desktop** (WSL 2 backend) running, or Docker Engine on Linux
* **Python 3.11+** on the host
* **Astro CLI** 1.48.0 — `winget install -e --id Astronomer.Astro --version 1.48.0`
  (if winget also installs Podman, keep Docker as the runtime: `astro config set -g container.binary docker`)
* For Milestone 3: an AWS Free Tier account (and optionally the AWS CLI)

All commands below are PowerShell, run from the repository root.

## 1. Setup and data (starter prerequisites)

```powershell
git clone https://github.com/AbdullahSaood850/propval-mlops-a03.git
cd propval-mlops-a03
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt

# Deterministic 60/20/10/10 split -> data/*.csv
python include/ml/load_data.py --output-dir data --seed 42

# Champion v1.0.0 = Ridge baseline
python include/ml/train.py --data-path data/baseline_train.csv --model-name ridge --output-path artifacts/champion/model.joblib
python include/ml/evaluate.py --model-path artifacts/champion/model.joblib --eval-path data/eval_holdout.csv --metrics-path artifacts/champion/metrics.json --model-version 1.0.0 --model-family Ridge
```
Expected baseline: RMSE 0.7222 · MAE 0.5281 · R² 0.6165.

## 2. Airflow (Astro) — Milestone 1

```powershell
docker build -f Dockerfile.astro -t propval-airflow:local .
astro dev start --image-name propval-airflow:local --wait 5m
```
* UI: http://localhost:8080 — both DAGs should load with zero import errors
  (`astro dev run dags list-import-errors` prints "No data found").
* `data/` and `artifacts/` are bind-mounted into the containers, so a model promoted by
  Airflow appears in the host's `artifacts/champion/` immediately.
* After editing `requirements.txt` or `packages.txt`, rebuild the image and run
  `astro dev restart --image-name propval-airflow:local`. DAG/`include/` edits are picked up live.

**Run the pipelines**
```powershell
astro dev run dags unpause retrain_and_promote_pipeline
astro dev run dags trigger retrain_and_promote_pipeline     # promotes HGB -> v2.0.0 on the first run
astro dev run dags unpause batch_scoring_pipeline
astro dev run dags trigger batch_scoring_pipeline           # writes artifacts/batch_stats.json
python scripts/make_table1.py                               # Table 1 as Markdown
astro dev pytest tests/dags                                 # DAG structure + gate tests
```
Reset to the Ridge v1.0.0 champion (to replay a promotion): `.\scripts\reset_baseline.ps1`

**Retrain DAG** — merge `baseline_train` + `new_batch` → validate (schema, nulls, dtypes, domain
ranges) → train RandomForest and HistGradientBoosting **in parallel** → evaluate each on
`eval_holdout.csv` → `@task.branch` gate (R² ≥ 0.78 **and** ΔR² ≥ 0.005) → `promote_challenger`
(archive to `artifacts/archive/v<old>/`, install winner, bump to the next major version) or
`keep_current_champion` → `log_pipeline_summary` (`NONE_FAILED_MIN_ONE_SUCCESS`).
XComs carry only small dicts and file paths.

**Batch DAG** (`0 */6 * * *`) — `check_inputs_and_model` → `run_batch_inference` → in parallel
`save_batch_predictions` (`artifacts/predictions/batch_<run_id>.csv`) and
`compute_monitoring_stats` (`artifacts/batch_stats.json`).

**Failure → retry → recovery demo** (`retries=2`, `retry_delay=20s`)
```powershell
Rename-Item data\incoming_scoring.csv incoming_scoring.csv.bak
astro dev run dags trigger batch_scoring_pipeline           # 3 failed attempts in ~1 min -> run failed
Rename-Item data\incoming_scoring.csv.bak incoming_scoring.csv
astro dev run dags trigger batch_scoring_pipeline           # clean recovery run
```

Stop Airflow with `astro dev stop`.

## 3. FastAPI service — Milestone 2

```powershell
Copy-Item .env.example .env        # optional; defaults already match local use
uvicorn app.main:app --host 0.0.0.0 --port 8000
```
* Swagger UI: http://127.0.0.1:8000/docs
* Startup **fails fast** (exit code 3, CRITICAL log line) if `model.joblib`/`metrics.json` is missing.

| Endpoint | Purpose |
|---|---|
| `GET /health` | `{"status":"ok","model_loaded":true,"model_version":"…"}` |
| `POST /predict` | one record → `predicted_median_value`, `model_version`, `latency_ms`, `inference_source` |
| `POST /predict/batch` | `{"records":[…]}` (1–50) → predictions + count/mean/min/max |
| `GET /model/info` | version, family, feature names, RMSE/MAE/R², promotion timestamp |
| `GET /stats` | predictions served + mean latency since startup (from the JSONL audit log) + `batch_stats.json` |
| `POST /model/reload` | thread-safe hot swap from disk; returns previous and new version |

Input validation (Pydantic v2, HTTP 422 on failure): all 8 fields required, unknown fields
rejected, `MedInc` (0, 20], `HouseAge` [0, 100], `AveRooms` (0, 200], `AveBedrms` (0, 50],
`Population` (0, 50000], `AveOccup` (0, 2000], `Latitude` [32, 42.5], `Longitude` [-125, -114].

Every `/predict` and `/predict/batch` call appends a JSON line to
`artifacts/prediction_log.jsonl` via FastAPI `BackgroundTasks`.

**Configuration** — environment variables (template: `.env.example`): `MODEL_PATH`,
`METADATA_PATH`, `BATCH_STATS_PATH`, `PREDICTION_LOG_PATH`, `API_HOST`, `API_PORT`,
`INFERENCE_MODE` (`local` | `sagemaker`), `SAGEMAKER_ENDPOINT_NAME`, `AWS_REGION`,
`SAGEMAKER_FALLBACK_LOCAL`, `API_BASE_URL`.

## 4. Frontend card

In a second terminal (API must be running):
```powershell
.\.venv\Scripts\Activate.ps1
streamlit run frontend/app.py --server.port 8501
```
Open http://localhost:8501. The card has the 8 feature inputs + **Predict**, a **Model & Batch
Stats** card (`/model/info` + `/stats`), and **Reload Champion Model** (`/model/reload`).
Presets include an invalid example to show the 422 handling. Set `API_BASE_URL` to point it at
another server.

## 5. Automated test client

```powershell
python client/test_client.py                       # default http://127.0.0.1:8000
python client/test_client.py --markdown            # also prints Table 2 as Markdown
python client/test_client.py --base-url http://<EC2_PUBLIC_IP>:8000
```
Checks `/health`, `/model/info`, 3 valid + 1 invalid `/predict`, `/predict/batch` (3 records),
`/stats`, `/model/reload`; exits non-zero if any check fails.

Unit tests: `python -m pytest tests/api -q`

## 6. Docker (FastAPI image)

The image bundles `artifacts/champion/`, so generate/promote the champion first (steps 1–2).
```powershell
docker build -t propval-api:2.0.0 .
docker run -d --name propval-api -p 8000:8000 propval-api:2.0.0
python client/test_client.py
docker logs propval-api
docker rm -f propval-api
```
To serve the live host artifacts (Airflow promotions + `batch_stats.json`) instead of the
bundled copy, mount them:
`docker run -d --name propval-api -p 8000:8000 -v "${PWD}/artifacts:/app/artifacts" propval-api:2.0.0`

## 7. AWS deployment — Milestone 3

Region: **ap-south-1 (Mumbai)**. The full click-by-click walkthrough, including account
creation, IAM, screenshots and troubleshooting, is in **[aws/AWS_GUIDE.md](aws/AWS_GUIDE.md)**.

| File | Role |
|---|---|
| `aws/sagemaker_train.py` | SageMaker scikit-learn (1.2-1) entry point: trains the HGB champion pipeline; `model_fn` / `input_fn` / `predict_fn` / `output_fn` for serving |
| `aws/sagemaker_launcher.py` | run in a SageMaker notebook: uploads data, runs the Training Job → `model.tar.gz`, deploys a **Serverless** endpoint (2048 MB, max concurrency 2) |
| `aws/invoke_endpoint.py` | boto3 `invoke_endpoint` verification |
| `aws/ec2_setup.sh` | Docker + swap + clone on Ubuntu 24.04 t3.micro |
| `aws/iam_ec2_invoke_policy.json` | least-privilege inline policy for the EC2 instance role |
| `aws/lambda_function.py` | stdlib-only Lambda proxy: validates the 8 keys (400), forwards to `<EC2_API_URL>/predict`, logs latency to CloudWatch |
| `aws/teardown.py` | deletes endpoint/config/model, notebook, Lambda URL/function, stops/terminates EC2, lists leftovers |
| `scripts/measure_latency.py` | cold vs warm latency per deployment path → Table 3 |

**SageMaker (notebook instance terminal)**
```bash
git clone https://github.com/AbdullahSaood850/propval-mlops-a03.git && cd propval-mlops-a03
source activate python3 && pip install -r aws/requirements-sagemaker.txt
python include/ml/load_data.py --output-dir data --seed 42
python aws/sagemaker_launcher.py
python aws/invoke_endpoint.py --region ap-south-1 --endpoint propval-hgb-serverless
```

**EC2 (Ubuntu 24.04, t3.micro, IAM role `propval-ec2-role`)**
```bash
curl -fsSL https://raw.githubusercontent.com/AbdullahSaood850/propval-mlops-a03/main/aws/ec2_setup.sh | bash
# from the laptop: scp artifacts/champion/{model.joblib,metrics.json} to ~/propval-mlops-a03/artifacts/champion/
cd ~/propval-mlops-a03 && docker build -t propval-api:2.0.0 .
docker run -d --name propval-api --restart unless-stopped --network host \
  -e INFERENCE_MODE=sagemaker -e SAGEMAKER_ENDPOINT_NAME=propval-hgb-serverless -e AWS_REGION=ap-south-1 \
  propval-api:2.0.0
```
From the laptop: `python client/test_client.py --base-url http://<EC2_IP>:8000`.
Credentials come from the instance role. No keys are passed to the container.

**Lambda:** Python 3.13, paste `aws/lambda_function.py`, set env `EC2_API_URL=http://<EC2_IP>:8000`,
timeout 30 s, then create a Function URL (auth NONE):
```powershell
curl.exe -s -X POST $URL -H "Content-Type: application/json" --data-binary "@aws/samples/valid.json"
curl.exe -s -i -X POST $URL -H "Content-Type: application/json" --data-binary "@aws/samples/invalid_missing_field.json"
```

**Latency (Table 3):** `python scripts/measure_latency.py --label "<row>" --url <url>`, then `--table`.

**Teardown (CloudShell):**
`python3 teardown.py --region ap-south-1 --ec2-instance-id <id> --ec2-action terminate --delete-notebook`

---

## Security and hygiene
* `.env`, `*.pem`, AWS credentials, `data/*.csv` and model binaries are git-ignored.
* On EC2 the API gets AWS access from an **IAM instance role** — no keys in code or Git.
* All Python dependencies and Docker base images are pinned to exact versions.
