"""
One-command Task 8 setup: create (or update) the `propval-proxy` Lambda + public Function URL.

Run in AWS CloudShell (region Mumbai) from the repo root - it already has boto3
and your console credentials, so no access keys ever touch the laptop:

    python3 aws/lambda_deploy.py                       # finds the running `propval-api` EC2 IP
    python3 aws/lambda_deploy.py --ec2-url http://1.2.3.4:8000

What it does (idempotent - safe to re-run):
  1. IAM role `propval-lambda-role` with only AWSLambdaBasicExecutionRole (CloudWatch logs)
  2. Function `propval-proxy`: Python 3.13, x86_64, 128 MB, 30 s timeout,
     code = aws/lambda_function.py, env EC2_API_URL
  3. Function URL with AuthType NONE + the two public-invoke permissions
  4. Smoke test: valid body -> expect 200, missing Longitude -> expect 400
"""

import argparse
import io
import json
import pathlib
import time
import urllib.error
import urllib.request
import zipfile

import boto3
from botocore.exceptions import ClientError, ParamValidationError

HERE = pathlib.Path(__file__).resolve().parent
ROLE_NAME = "propval-lambda-role"
BASIC_LOGS_POLICY = "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
TRUST = {
    "Version": "2012-10-17",
    "Statement": [{"Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"},
                   "Action": "sts:AssumeRole"}],
}


def find_ec2_url(region: str) -> str:
    ec2 = boto3.client("ec2", region_name=region)
    resp = ec2.describe_instances(Filters=[
        {"Name": "tag:Name", "Values": ["propval-api"]},
        {"Name": "instance-state-name", "Values": ["running"]},
    ])
    for res in resp["Reservations"]:
        for inst in res["Instances"]:
            if inst.get("PublicIpAddress"):
                return f"http://{inst['PublicIpAddress']}:8000"
    raise SystemExit("No running EC2 instance named 'propval-api' with a public IP. "
                     "Start it, or pass --ec2-url http://<EC2_IP>:8000")


def ensure_role() -> str:
    iam = boto3.client("iam")
    try:
        arn = iam.get_role(RoleName=ROLE_NAME)["Role"]["Arn"]
        print(f"[role] exists: {arn}")
    except iam.exceptions.NoSuchEntityException:
        arn = iam.create_role(RoleName=ROLE_NAME, AssumeRolePolicyDocument=json.dumps(TRUST),
                              Description="PropVal Lambda proxy - CloudWatch logs only")["Role"]["Arn"]
        print(f"[role] created: {arn}")
    iam.attach_role_policy(RoleName=ROLE_NAME, PolicyArn=BASIC_LOGS_POLICY)
    return arn


def code_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.write(HERE / "lambda_function.py", arcname="lambda_function.py")
    return buf.getvalue()


def ensure_function(lam, name: str, role_arn: str, ec2_url: str) -> None:
    env = {"Variables": {"EC2_API_URL": ec2_url}}
    try:
        lam.get_function(FunctionName=name)
        exists = True
    except lam.exceptions.ResourceNotFoundException:
        exists = False

    if exists:
        lam.update_function_code(FunctionName=name, ZipFile=code_zip())
        lam.get_waiter("function_updated_v2").wait(FunctionName=name)
        lam.update_function_configuration(FunctionName=name, Runtime="python3.13",
                                          Timeout=30, MemorySize=128, Environment=env)
        lam.get_waiter("function_updated_v2").wait(FunctionName=name)
        print(f"[lambda] updated {name} (EC2_API_URL={ec2_url})")
        return

    # A freshly created IAM role takes a few seconds to become assumable by Lambda.
    for attempt in range(1, 13):
        try:
            lam.create_function(
                FunctionName=name, Runtime="python3.13", Architectures=["x86_64"],
                Role=role_arn, Handler="lambda_function.lambda_handler",
                Code={"ZipFile": code_zip()}, Timeout=30, MemorySize=128,
                Environment=env, Description="PropVal validation proxy -> EC2 FastAPI",
            )
            break
        except ClientError as exc:
            if exc.response["Error"]["Code"] == "InvalidParameterValueException" and attempt < 12:
                print(f"[lambda] waiting for IAM role to propagate ({attempt})...")
                time.sleep(5)
                continue
            raise
    lam.get_waiter("function_active_v2").wait(FunctionName=name)
    print(f"[lambda] created {name} (EC2_API_URL={ec2_url})")


def add_permission(lam, **kwargs) -> None:
    try:
        lam.add_permission(**kwargs)
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "ResourceConflictException":  # already granted
            raise


def ensure_url(lam, name: str) -> str:
    try:
        url = lam.get_function_url_config(FunctionName=name)["FunctionUrl"]
    except lam.exceptions.ResourceNotFoundException:
        url = lam.create_function_url_config(FunctionName=name, AuthType="NONE")["FunctionUrl"]
    # Public Function URLs need both statements (AWS added the second one in 2025).
    add_permission(lam, FunctionName=name, StatementId="FunctionURLAllowPublicAccess",
                   Action="lambda:InvokeFunctionUrl", Principal="*", FunctionUrlAuthType="NONE")
    try:
        add_permission(lam, FunctionName=name, StatementId="FunctionURLInvokeAllowPublicAccess",
                       Action="lambda:InvokeFunction", Principal="*", InvokedViaFunctionUrl=True)
    except ParamValidationError:  # older boto3 without InvokedViaFunctionUrl
        add_permission(lam, FunctionName=name, StatementId="FunctionURLInvokeAllowPublicAccess",
                       Action="lambda:InvokeFunction", Principal="*")
    print(f"[url] {url}  (auth NONE)")
    return url


def post(url: str, body: dict):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


def smoke_test(url: str) -> None:
    valid = json.loads((HERE / "samples" / "valid.json").read_text())
    invalid = json.loads((HERE / "samples" / "invalid_missing_field.json").read_text())
    for attempt in range(1, 7):  # a brand-new URL can return 403 for a few seconds
        status, text = post(url, valid)
        if status != 403:
            break
        print(f"[test] URL not live yet (403), retrying ({attempt})...")
        time.sleep(5)
    print(f"[test] valid   -> HTTP {status}: {text}")
    status, text = post(url, invalid)
    print(f"[test] invalid -> HTTP {status}: {text}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--function", default="propval-proxy")
    p.add_argument("--ec2-url", help="http://<EC2_IP>:8000 (default: auto-detect propval-api)")
    p.add_argument("--no-test", action="store_true")
    a = p.parse_args()

    ec2_url = (a.ec2_url or find_ec2_url(a.region)).rstrip("/")
    lam = boto3.client("lambda", region_name=a.region)
    ensure_function(lam, a.function, ensure_role(), ec2_url)
    url = ensure_url(lam, a.function)
    if not a.no_test:
        smoke_test(url)
    print(f"\nFunction URL (copy this to your laptop):\n{url}")


if __name__ == "__main__":
    main()
