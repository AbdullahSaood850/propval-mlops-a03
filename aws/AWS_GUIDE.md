# Milestone 3: AWS deployment guide (SageMaker AI, EC2, Lambda)

**Region throughout: `ap-south-1` (Asia Pacific, Mumbai).** It's the closest region to
Pakistan and supports SageMaker Serverless Inference. Before every step, check the region
selector in the console's top-right corner. Resources in another region are easy to forget
and keep billing.

Names used below. If you change one, change it everywhere.

| Resource | Name |
|---|---|
| SageMaker notebook instance | `propval-notebook` |
| SageMaker endpoint | `propval-hgb-serverless` |
| EC2 IAM role | `propval-ec2-role` |
| EC2 instance / key pair / security group | `propval-api` / `propval-key` / `propval-api-sg` |
| Lambda function | `propval-proxy` |

Rough order and time: account (30 min), then SageMaker (40 min), EC2 (45 min), Lambda (20 min),
measurements (30 min), and teardown (10 min). **Do it all in one sitting** so nothing runs for days.

---

## 0. Create the AWS account (one time)

SageMaker isn't a separate account. It's a service inside your normal AWS account.

1. Go to https://aws.amazon.com/free and click **Create a free account**.
2. Use your email, set an account name (e.g. `propval-student`), and verify the email code.
3. **Plan:** choose the **Free plan** if it's offered. New accounts get promotional credits, and
   the free plan cannot run up charges. If a later step says the service isn't available on the
   free plan, upgrade to the paid plan from the Billing console. Your credits and Free Tier
   still apply.
4. **Contact info:** choose Personal, enter your Pakistani address, and enter your phone number
   as **+92 3xx xxxxxxx** (country code Pakistan).
5. **Payment:** you need a Visa or Mastercard debit/credit card with **international online
   transactions enabled**. Many Pakistani banks disable this by default, so turn it on in your
   bank app or call the helpline first. AWS places a small temporary verification hold (about
   USD 1), which is reversed.
6. **Identity check:** an SMS or voice call to your +92 number gives you a 4-digit code.
7. Choose **Basic support (free)** and finish. Activation can take a few minutes, and sometimes
   up to 24 hours.

**Secure and protect the account (please do this):**
1. Console → your name (top right) → **Security credentials** → **Assign MFA device** for the
   root user (use an authenticator app).
2. Console → **Billing and Cost Management** → **Budgets** → **Create budget** → *Zero spend
   budget* (or a monthly cost budget of USD 1) → enter your email. You'll get an email if
   anything starts to cost money.
3. Do **not** create access keys for the root user. Nothing in this guide needs keys on your
   laptop: SageMaker uses the notebook's role, EC2 uses an instance role, and admin commands
   run in **CloudShell**, the `>_` icon in the console header.

---

## Task 6: SageMaker AI training and serverless endpoint

### 6.1 Create the notebook instance (it creates the execution role too)
1. Console search: **Amazon SageMaker AI**. Check the region is **Asia Pacific (Mumbai)**.
2. Left menu: **Applications and IDEs → Notebooks** (sometimes listed as *Notebook instances*)
   → **Create notebook instance**.
3. **Name:** `propval-notebook`. **Instance type:** `ml.t3.medium` (Free Tier eligible).
   **Platform:** the default Amazon Linux 2 / JupyterLab option.
4. **Permissions → IAM role → Create a new role**. Under *S3 buckets you specify*, choose
   **Any S3 bucket** (or "None" plus the default `sagemaker-*` buckets), then **Create role**.
   This role is attached to the notebook, so the code never needs keys.
5. Leave everything else as default, click **Create notebook instance**, and wait until the
   status is **InService** (about 3–5 min).

### 6.2 Train and deploy from the notebook terminal
1. Click **Open JupyterLab**, then **File → New → Terminal**.
2. Run:
   ```bash
   cd ~/SageMaker
   git clone https://github.com/AbdullahSaood850/propval-mlops-a03.git
   cd propval-mlops-a03
   source activate python3
   pip install -q -r aws/requirements-sagemaker.txt
   python include/ml/load_data.py --output-dir data --seed 42
   python aws/sagemaker_launcher.py
   ```
3. What happens, in about 10–15 minutes:
   * The train and eval CSVs are uploaded to `s3://sagemaker-ap-south-1-<account-id>/propval/data/`.
   * A **Training Job** `propval-hgb-<timestamp>` starts on `ml.m5.xlarge`. Its logs stream
     `eval_rmse=…; eval_mae=…; eval_r2=…`, and R² should be about 0.86.
   * `model.tar.gz` is written to `s3://sagemaker-ap-south-1-<account-id>/propval/models/<job>/output/`.
   * The **Serverless endpoint** `propval-hgb-serverless` is created with 2048 MB memory and
     max concurrency 2.
   * A first `invoke_endpoint` call prints the prediction. It's slow because it's a cold start.
4. Verify again with the evidence script (this is what you screenshot):
   ```bash
   python aws/invoke_endpoint.py --region ap-south-1 --endpoint propval-hgb-serverless
   ```

**If something fails:**
* `No such file or directory: …/data/baseline_train.csv`: run
  `python include/ml/load_data.py --output-dir data --seed 42` from the repo root first.
* `ResourceLimitExceeded` (new accounts often have a quota of **0** for training-job instances):
  use **Plan B**. It trains on the notebook instance itself, which the brief allows ("Free Tier
  notebook instance such as ml.t3.medium"), packages `model.tar.gz`, uploads it to the default
  bucket, and deploys the same serverless endpoint:
  ```bash
  bash aws/make_sklearn12_env.sh                     # one-time, ~2-4 min: sklearn 1.2.1 = serving container
  python aws/sagemaker_launcher.py --train-in-notebook
  ```
  For the report, screenshot the S3 object `propval/models/notebook-…/model.tar.gz` instead of a
  Training Job.
* A training job succeeded but the deploy failed: rerun just the deploy with the printed artifact
  path, e.g.
  `python aws/sagemaker_launcher.py --skip-train --model-data s3://…/output/model.tar.gz`.
* `AccessDenied` on S3: the notebook role needs access to the `sagemaker-ap-south-1-*` bucket
  (see step 6.1.4).

### 6.3 Screenshots (Task 6)
- [ ] SageMaker AI → **Inference → Endpoints** → `propval-hgb-serverless`. Status **InService**,
      region Mumbai, and the endpoint configuration showing *Serverless, 2048 MB, max concurrency 2*.
- [ ] **Training → Training jobs** → your job: *Completed*, with the S3 model artifact path and
      the `eval:r2` metric.
- [ ] Terminal: `python aws/invoke_endpoint.py …`, showing the command and the returned predictions.

### 6.4 Stop the notebook now
You only needed it to launch the job. **Notebooks → propval-notebook → Actions → Stop.**
The endpoint keeps working; serverless endpoints cost nothing while idle.

---

## Task 7: FastAPI container on EC2

### 7.1 IAM role so the container can call SageMaker (no keys)
1. Console: **IAM → Roles → Create role**. Trusted entity: **AWS service → EC2**. Click **Next**.
2. Skip the managed policies, then **Next**. Name it `propval-ec2-role` and **Create role**.
3. Open the role → **Add permissions → Create inline policy → JSON**. Paste the contents of
   [`aws/iam_ec2_invoke_policy.json`](iam_ec2_invoke_policy.json). It allows only
   `sagemaker:InvokeEndpoint` on `propval-hgb-serverless`. Name it `propval-invoke-endpoint`
   and save.

### 7.2 Launch the instance
EC2 → (region Mumbai) → **Launch instance**:
1. **Name:** `propval-api`.
2. **AMI:** **Ubuntu Server 24.04 LTS (HVM), SSD Volume Type**, 64-bit (x86), marked *Free tier eligible*.
3. **Instance type:** `t3.micro` (Free tier eligible).
4. **Key pair → Create new key pair:** name `propval-key`, type RSA, format **.pem**. The
   download happens once. Save it as `C:\Users\<you>\.ssh\propval-key.pem`, **outside the repo**.
5. **Network settings → Edit:** create a security group named `propval-api-sg`:
   * Rule 1: **SSH**, TCP 22, Source **My IP**. The console fills in your current public IP/32.
   * Rule 2: **Add security group rule**, Custom TCP **8000**, Source **Anywhere-IPv4 (0.0.0.0/0)**.
6. **Storage:** 16 GiB gp3. The Free Tier allows 30 GiB, and the Docker build needs headroom.
7. **Advanced details → IAM instance profile:** `propval-ec2-role`.
8. **Launch instance**. When the state is **Running**, copy the **Public IPv4 address**.
   It's called `<EC2_IP>` below.

> If your home internet IP changes (common with Pakistani ISPs), SSH will start timing out.
> Edit `propval-api-sg` → SSH rule → Source → **My IP** again.

### 7.3 Connect from Windows PowerShell
```powershell
# Lock down the key file (OpenSSH refuses keys that other users can read)
icacls "$env:USERPROFILE\.ssh\propval-key.pem" /inheritance:r /grant:r "$($env:USERNAME):R"
ssh -i "$env:USERPROFILE\.ssh\propval-key.pem" ubuntu@<EC2_IP>
```
(Alternative: EC2 → instance → **Connect → EC2 Instance Connect**, which opens a browser terminal.)

### 7.4 Install Docker and get the code (on EC2)
```bash
curl -fsSL https://raw.githubusercontent.com/AbdullahSaood850/propval-mlops-a03/main/aws/ec2_setup.sh | bash
exit            # log out so the docker group applies, then ssh in again
```

### 7.5 Copy the champion model (from your laptop, in a new PowerShell window)
Model binaries are deliberately not in Git, so copy the Airflow-promoted champion across:
```powershell
cd "d:\Abdullah Docs\BS AI\ML Oops\Assignments\Assignment03_MLOps\propval-mlops-a03"
scp -i "$env:USERPROFILE\.ssh\propval-key.pem" artifacts\champion\model.joblib artifacts\champion\metrics.json ubuntu@<EC2_IP>:~/propval-mlops-a03/artifacts/champion/
```

### 7.6 Build the image and run it in local mode first (on EC2)
```bash
cd ~/propval-mlops-a03
docker build -t propval-api:2.0.0 .          # ~4-6 min on t3.micro
docker run -d --name propval-api --restart unless-stopped --network host \
  -e INFERENCE_MODE=local propval-api:2.0.0
docker ps
curl -s localhost:8000/health
```
`--network host` lets the container reach the EC2 instance-metadata service, which is where the
IAM role credentials come from. It also exposes port 8000 directly.

**Measure EC2 local mode now** (Table 3 row 2), from your laptop:
```powershell
python scripts/measure_latency.py --label "EC2 FastAPI (Local Mode)" --url http://<EC2_IP>:8000/predict
```

### 7.7 Switch to SageMaker mode (on EC2)
```bash
docker rm -f propval-api
docker run -d --name propval-api --restart unless-stopped --network host \
  -e INFERENCE_MODE=sagemaker \
  -e SAGEMAKER_ENDPOINT_NAME=propval-hgb-serverless \
  -e AWS_REGION=ap-south-1 \
  propval-api:2.0.0
docker ps
docker logs propval-api | tail -5            # shows "mode=sagemaker"
```

### 7.8 Verify from your laptop
1. Browser: `http://<EC2_IP>:8000/docs`
2. PowerShell:
   ```powershell
   python client/test_client.py --base-url http://<EC2_IP>:8000
   ```
   The `/predict` rows should show `src=sagemaker`.

**If `/predict` returns 502:** run `docker logs propval-api`.
* "Unable to locate credentials" means the IAM role isn't attached (step 7.2.7), or `--network host` is missing.
* "AccessDenied" means the inline policy is wrong (step 7.1).
* "Could not find endpoint" means the endpoint name or region is wrong.

### 7.9 Screenshots (Task 7)
- [ ] EC2 **instance summary**: name, `t3.micro`, *Running*, public IP, IAM role
      `propval-ec2-role`, and the Mumbai region.
- [ ] **Security group → Inbound rules**: 22 from `x.x.x.x/32`, and 8000 from `0.0.0.0/0`.
- [ ] SSH terminal: `docker ps` showing `propval-api` Up, plus `docker logs propval-api | tail` with `mode=sagemaker`.
- [ ] Browser: `http://<EC2_IP>:8000/docs`.
- [ ] Laptop terminal: `python client/test_client.py --base-url http://<EC2_IP>:8000` with 9/9 PASS and `src=sagemaker`.

---

## Task 8: Lambda proxy

### 8.1 Create the function

**Shortcut:** in CloudShell from the repo root, `python3 aws/lambda_deploy.py` does steps 1–6 below
(role, function, env var, public Function URL) and runs a 200/400 smoke test. Re-running it is safe.

1. Console: **Lambda** (region Mumbai) → **Create function** → *Author from scratch*.
2. **Name:** `propval-proxy`. **Runtime:** **Python 3.13**. **Architecture:** x86_64.
   Execution role: *Create a new role with basic Lambda permissions*, which lets it write CloudWatch logs.
3. **Code** tab: replace `lambda_function.py` with the contents of
   [`aws/lambda_function.py`](lambda_function.py), then click **Deploy**.
   (The handler stays `lambda_function.lambda_handler`.)
4. **Configuration → General configuration → Edit:** Timeout **30 sec**, Memory 128 MB.
5. **Configuration → Environment variables → Edit:** `EC2_API_URL` = `http://<EC2_IP>:8000`
   (no trailing slash).
6. **Configuration → Function URL → Create function URL:** Auth type **NONE**, then save. Copy the
   URL, e.g. `https://abc123.lambda-url.ap-south-1.on.aws/`.
7. (Optional) **Test** tab: create an event from [`aws/samples/lambda_test_event.json`](samples/lambda_test_event.json).

### 8.2 Call it from your laptop (PowerShell, repo root)
```powershell
$URL = "https://<your-id>.lambda-url.ap-south-1.on.aws/"

# Valid request -> 200 with api_response + proxy.round_trip_ms
curl.exe -s -X POST $URL -H "Content-Type: application/json" --data-binary "@aws/samples/valid.json"

# Invalid request (Longitude missing) -> 400 with a clear message
curl.exe -s -i -X POST $URL -H "Content-Type: application/json" --data-binary "@aws/samples/invalid_missing_field.json"
```
PowerShell-native alternative:
```powershell
Invoke-RestMethod -Method Post -Uri $URL -ContentType "application/json" -InFile aws/samples/valid.json | ConvertTo-Json -Depth 5
```
Git Bash or Linux equivalent:
```bash
curl -s -X POST "$URL" -H 'Content-Type: application/json' -d @aws/samples/valid.json
```

### 8.3 CloudWatch logs
Lambda → `propval-proxy` → **Monitor → View CloudWatch logs** → the latest log stream. Each call
has a JSON line such as
`{"service": "propval-lambda-proxy", "status": 200, "round_trip_ms": …, "inference_source": "sagemaker"}`,
and the invalid call has `"status": 400`.

### 8.4 Screenshots (Task 8)
- [ ] PowerShell: both curl commands with their responses, showing 200 for valid and 400 for invalid.
- [ ] Lambda **Configuration → Function URL** (auth NONE) and **Environment variables**.
- [ ] CloudWatch log stream showing both invocations.

---

## Table 3: latency measurements (from your laptop)

Cold numbers only mean something if the path is actually cold, so measure in this order:

| Row | How to get a true cold first request | Command |
|---|---|---|
| Local FastAPI | restart uvicorn on your laptop, then measure | `python scripts/measure_latency.py --label "Local FastAPI" --url http://127.0.0.1:8000/predict` |
| EC2 local mode | step 7.6, right after `docker run` | `--label "EC2 FastAPI (Local Mode)" --url http://<EC2_IP>:8000/predict` |
| EC2 → SageMaker | leave the endpoint idle **≥ 15 min** (no invokes), then measure | `--label "EC2 FastAPI -> SageMaker Serverless" --url http://<EC2_IP>:8000/predict` |
| Lambda → EC2 | first call after deploying or editing the Lambda config | `--label "Lambda Function URL -> EC2" --url $URL` |

Then print the table: `python scripts/measure_latency.py --table`. Send me the output and what you
observed, and I'll draft the 150-word analysis from your numbers.

---

## Teardown (do this right after the screenshots)

### Option A: one script in CloudShell (recommended)
1. Console → CloudShell icon `>_` (region Mumbai) → **Actions → Upload file** → `aws/teardown.py`.
2. Run:
   ```bash
   python3 teardown.py --region ap-south-1 --ec2-instance-id <i-xxxxxxxx> --ec2-action terminate --dry-run   # preview
   python3 teardown.py --region ap-south-1 --ec2-instance-id <i-xxxxxxxx> --ec2-action terminate --delete-notebook
   ```
   It deletes the SageMaker endpoint, endpoint config and model, stops and deletes the notebook,
   deletes the Lambda Function URL and function, and terminates EC2. Then it prints what's left.
   (Use `--ec2-action stop` if you'd rather keep the instance stopped. A stopped instance still
   counts its EBS volume against the 30 GiB Free Tier.)

### Option B: console
1. SageMaker AI → Inference → **Endpoints** → `propval-hgb-serverless` → Delete. Then delete it under
   **Endpoint configurations** and **Models** too.
2. SageMaker AI → **Notebooks** → `propval-notebook` → Stop → Delete.
3. Lambda → `propval-proxy` → Configuration → Function URL → **Delete**, then Actions → **Delete function**.
4. EC2 → Instances → `propval-api` → Instance state → **Terminate** (or Stop).

### Confirm nothing billable is left
- [ ] SageMaker AI → Endpoints list is **empty**, and Notebooks shows none or *Stopped*.
- [ ] EC2 → Instances: `propval-api` is **Terminated** or **Stopped**. Elastic IPs: none.
- [ ] Lambda: function deleted, or it has no Function URL.
- [ ] The `teardown.py` output ends with `none` for every line.
- [ ] Billing → **Bills** / **Free Tier** page: no unexpected usage.
- [ ] Optional: empty the `sagemaker-ap-south-1-<id>` S3 bucket (a few MB, inside the Free Tier).

**Teardown screenshots:** SageMaker Endpoints page (empty, region visible), EC2 instance
*Terminated*/*Stopped*, and the CloudShell `teardown.py` verification output.
