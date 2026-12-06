"""
Launch the SageMaker Training Job and deploy a Serverless Inference Endpoint.

Run this INSIDE a SageMaker notebook instance terminal (it uses the notebook's
execution role — no access keys anywhere). Full walkthrough: aws/AWS_GUIDE.md.

    source activate python3
    pip install -r aws/requirements-sagemaker.txt
    python include/ml/load_data.py --output-dir data --seed 42
    python aws/sagemaker_launcher.py                      # train + deploy + test
    python aws/sagemaker_launcher.py --skip-train --model-data s3://.../model.tar.gz

Steps:
  1. upload train (baseline_train + new_batch) and eval (eval_holdout) CSVs to
     the default session bucket
  2. run a short Training Job (ml.m5.xlarge, Free Tier training hours) with
     aws/sagemaker_train.py -> model.tar.gz in s3://<default-bucket>/propval/...
  3. deploy a Serverless endpoint (2048 MB, max concurrency 2, scales to zero)
  4. invoke it once with boto3 to prove it works

Plan B (training-job quota = 0 -> ResourceLimitExceeded):
    bash aws/make_sklearn12_env.sh
    python aws/sagemaker_launcher.py --train-in-notebook
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import boto3
import pandas as pd
import sagemaker
from sagemaker.serverless import ServerlessInferenceConfig
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel

REPO = Path(__file__).resolve().parents[1]
FRAMEWORK_VERSION = "1.2-1"  # newest sklearn image with BOTH training and inference
PREFIX = "propval"
SAMPLE = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
          "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}


def stage_channels() -> Path:
    """Write data/sm/train/train.csv (baseline + new_batch) and data/sm/eval/eval.csv."""
    data = REPO / "data"
    needed = [data / f for f in ("baseline_train.csv", "new_batch.csv", "eval_holdout.csv")]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        raise SystemExit(
            f"Missing data files: {missing}\n"
            "Run first (from the repo root):  python include/ml/load_data.py --output-dir data --seed 42"
        )
    stage = data / "sm"
    (stage / "train").mkdir(parents=True, exist_ok=True)
    (stage / "eval").mkdir(parents=True, exist_ok=True)
    train = pd.concat([pd.read_csv(needed[0]), pd.read_csv(needed[1])], ignore_index=True)
    train.to_csv(stage / "train" / "train.csv", index=False)
    pd.read_csv(needed[2]).to_csv(stage / "eval" / "eval.csv", index=False)
    print(f"Staged {len(train):,} training rows in {stage}")
    return stage


def upload_channels(session: sagemaker.Session, bucket: str) -> dict:
    """Stage both channels locally and push them to the default bucket."""
    stage = stage_channels()
    uris = {
        "train": session.upload_data(str(stage / "train"), bucket, f"{PREFIX}/data/train"),
        "eval": session.upload_data(str(stage / "eval"), bucket, f"{PREFIX}/data/eval"),
    }
    print(f"Uploaded channels -> {uris}")
    return uris


def train_in_notebook(session, bucket, args) -> str:
    """Train ON this notebook instance, package model.tar.gz, upload to S3.

    Fallback for new accounts whose training-job instance quota is 0
    (ResourceLimitExceeded). The brief allows training on the Free Tier
    notebook instance. It uses a separate interpreter with scikit-learn 1.2.1
    (args.trainer_python) so the pickle matches the 1.2-1 serving container
    exactly. See aws/AWS_GUIDE.md -> "Plan B".
    """
    import subprocess
    import tarfile

    trainer = Path(args.trainer_python).expanduser()
    if not trainer.exists():
        raise SystemExit(
            f"Trainer interpreter not found: {trainer}\n"
            "Create it first:  bash aws/make_sklearn12_env.sh"
        )
    stage = stage_channels()
    model_dir = stage / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(trainer), str(REPO / "aws" / "sagemaker_train.py"),
           "--train", str(stage / "train"), "--eval", str(stage / "eval"),
           "--model-dir", str(model_dir), "--model-version", args.model_version,
           "--random-state", "42"]
    print("Training on the notebook instance:\n  " + " ".join(cmd))
    subprocess.run(cmd, check=True)

    tar_path = stage / "model.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tar:  # files at the archive root, as SageMaker expects
        for name in ("model.joblib", "metadata.json"):
            tar.add(model_dir / name, arcname=name)
    key_prefix = f"{PREFIX}/models/notebook-{time.strftime('%Y%m%d-%H%M%S')}"
    model_data = session.upload_data(str(tar_path), bucket, key_prefix)
    print(f"\nModel artifact: {model_data}")
    return model_data


def run_training(session, role, bucket, args) -> str:
    estimator = SKLearn(
        entry_point="sagemaker_train.py",
        source_dir=str(REPO / "aws"),
        framework_version=FRAMEWORK_VERSION,
        py_version="py3",
        role=role,
        instance_type=args.train_instance,
        instance_count=1,
        base_job_name="propval-hgb",
        output_path=f"s3://{bucket}/{PREFIX}/models",
        hyperparameters={"model-version": args.model_version, "random-state": 42},
        metric_definitions=[
            {"Name": "eval:rmse", "Regex": r"eval_rmse=([0-9.]+);"},
            {"Name": "eval:mae", "Regex": r"eval_mae=([0-9.]+);"},
            {"Name": "eval:r2", "Regex": r"eval_r2=([0-9.]+);"},
        ],
        max_run=15 * 60,  # hard stop: never bill more than 15 minutes
        sagemaker_session=session,
    )
    estimator.fit(upload_channels(session, bucket), wait=True, logs=True)
    print(f"\nTraining job: {estimator.latest_training_job.name}")
    print(f"Model artifact: {estimator.model_data}")
    return estimator.model_data


def serving_code_dir() -> Path:
    """A source_dir holding ONLY the inference script.

    The container pip-installs source_dir at every cold start, so shipping
    the whole aws/ folder would only make cold starts slower.
    """
    import shutil

    code = REPO / "data" / "sm" / "code"
    code.mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO / "aws" / "sagemaker_train.py", code / "sagemaker_train.py")
    return code


def latest_model_data(session, bucket: str) -> str:
    """Newest model.tar.gz under s3://<bucket>/propval/models/ (for --skip-train)."""
    s3 = session.boto_session.client("s3")
    newest = None
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket,
                                                              Prefix=f"{PREFIX}/models/"):
        for obj in page.get("Contents", []):
            if obj["Key"].endswith("model.tar.gz") and (
                    newest is None or obj["LastModified"] > newest["LastModified"]):
                newest = obj
    if newest is None:
        raise SystemExit(f"No model.tar.gz under s3://{bucket}/{PREFIX}/models/ - train first.")
    return f"s3://{bucket}/{newest['Key']}"


def delete_endpoint_if_exists(session, name: str) -> None:
    """--replace: remove endpoint, its config and model(s) so the name can be reused."""
    from botocore.exceptions import ClientError

    sm = session.boto_session.client("sagemaker")
    try:
        cfg_name = sm.describe_endpoint(EndpointName=name)["EndpointConfigName"]
    except ClientError:
        print(f"No existing endpoint '{name}' to replace.")
        return
    models = [v["ModelName"] for v in
              sm.describe_endpoint_config(EndpointConfigName=cfg_name)["ProductionVariants"]]
    print(f"Replacing endpoint '{name}' (config {cfg_name}, models {models}) ...")
    sm.delete_endpoint(EndpointName=name)
    sm.get_waiter("endpoint_deleted").wait(EndpointName=name)
    sm.delete_endpoint_config(EndpointConfigName=cfg_name)
    for m in models:
        sm.delete_model(ModelName=m)
    print("Old endpoint, config and model deleted.")


def deploy_serverless(session, role, model_data: str, args) -> None:
    model = SKLearnModel(
        model_data=model_data,
        role=role,
        entry_point="sagemaker_train.py",
        source_dir=str(serving_code_dir()),
        framework_version=FRAMEWORK_VERSION,
        py_version="py3",
        name=f"{args.endpoint_name}-model-{time.strftime('%Y%m%d%H%M%S')}",
        sagemaker_session=session,
        env={
            # one worker + single-threaded math: predictable on a small serverless CPU share
            "OMP_NUM_THREADS": "1",
            "SAGEMAKER_MODEL_SERVER_WORKERS": "1",
            "SAGEMAKER_MODEL_SERVER_TIMEOUT": "120",
        },
    )
    model.deploy(
        endpoint_name=args.endpoint_name,
        serverless_inference_config=ServerlessInferenceConfig(
            memory_size_in_mb=args.memory_mb,
            max_concurrency=args.max_concurrency,
        ),
        wait=True,
    )
    print(f"Endpoint '{args.endpoint_name}' is InService "
          f"({args.memory_mb} MB, max concurrency {args.max_concurrency}).")


def smoke_test(region: str, endpoint: str, attempts: int = 4) -> None:
    """Invoke once; retry a few times because the very first call is a cold start."""
    from botocore.config import Config
    from botocore.exceptions import ClientError

    runtime = boto3.client("sagemaker-runtime", region_name=region,
                           config=Config(read_timeout=90, retries={"max_attempts": 1}))
    for attempt in range(1, attempts + 1):
        started = time.perf_counter()
        try:
            resp = runtime.invoke_endpoint(
                EndpointName=endpoint, ContentType="application/json",
                Accept="application/json", Body=json.dumps({"instances": [SAMPLE]}),
            )
        except ClientError as exc:
            print(f"attempt {attempt}: {exc.response['Error'].get('Message', exc)} "
                  f"({(time.perf_counter() - started) * 1000:.0f} ms)")
            time.sleep(15)
            continue
        body = json.loads(resp["Body"].read())
        print(f"attempt {attempt}: invoke_endpoint -> {body} "
              f"({(time.perf_counter() - started) * 1000:.0f} ms)")
        return
    print("Endpoint did not answer. Inspect: python aws/endpoint_logs.py")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--endpoint-name", default="propval-hgb-serverless")
    p.add_argument("--model-version", default="2.0.0")
    p.add_argument("--train-instance", default="ml.m5.xlarge")
    p.add_argument("--memory-mb", type=int, default=2048, choices=[1024, 2048])
    p.add_argument("--max-concurrency", type=int, default=2)
    p.add_argument("--skip-train", action="store_true", help="Deploy an existing --model-data")
    p.add_argument("--model-data", help="s3://.../model.tar.gz (with --skip-train)")
    p.add_argument("--train-in-notebook", action="store_true",
                   help="Plan B: train on this notebook instance (no training-job quota needed)")
    p.add_argument("--trainer-python", default="~/sk12/bin/python",
                   help="Interpreter with scikit-learn 1.2.1 (aws/make_sklearn12_env.sh)")
    p.add_argument("--replace", action="store_true",
                   help="Delete an existing endpoint with the same name before deploying")
    args = p.parse_args()

    session = sagemaker.Session()
    role = sagemaker.get_execution_role()
    bucket = session.default_bucket()
    print(f"Region: {session.boto_region_name} | bucket: {bucket} | role: {role}")

    if args.skip_train:
        model_data = args.model_data or latest_model_data(session, bucket)
        print(f"Reusing model artifact: {model_data}")
    elif args.train_in_notebook:
        model_data = train_in_notebook(session, bucket, args)
    else:
        model_data = run_training(session, role, bucket, args)

    if args.replace:
        delete_endpoint_if_exists(session, args.endpoint_name)
    deploy_serverless(session, role, model_data, args)
    smoke_test(session.boto_region_name, args.endpoint_name)


if __name__ == "__main__":
    main()
