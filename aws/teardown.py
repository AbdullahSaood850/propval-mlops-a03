"""
Tear down every billable PropVal resource and verify nothing is left.

Run in AWS CloudShell (it already has boto3 and your console credentials):

    python teardown.py --region ap-south-1 \
        --endpoint propval-hgb-serverless \
        --lambda-function propval-proxy \
        --ec2-instance-id i-0123456789abcdef0 --ec2-action stop \
        --notebook propval-notebook

Use --dry-run first to see what would be deleted. Each step is independent, so
a missing resource just prints "not found" and the script continues.
"""

from __future__ import annotations

import argparse

import boto3
from botocore.exceptions import ClientError


def _gone(exc: ClientError) -> bool:
    code = exc.response["Error"]["Code"]
    msg = exc.response["Error"].get("Message", "")
    return code in {"ResourceNotFoundException", "ValidationException",
                    "InvalidInstanceID.NotFound"} or "Could not find" in msg


def delete_sagemaker(sm, endpoint: str, dry: bool) -> None:
    print(f"\n[SageMaker] endpoint '{endpoint}'")
    try:
        desc = sm.describe_endpoint(EndpointName=endpoint)
    except ClientError as exc:
        if _gone(exc):
            print("  endpoint not found (already deleted)")
            desc = None
        else:
            raise
    config_name = desc["EndpointConfigName"] if desc else None
    models = []
    if config_name:
        cfg = sm.describe_endpoint_config(EndpointConfigName=config_name)
        models = [v["ModelName"] for v in cfg["ProductionVariants"]]
    print(f"  endpoint config: {config_name} | models: {models}")
    if dry:
        return
    if desc:
        sm.delete_endpoint(EndpointName=endpoint)
        print("  deleted endpoint")
    if config_name:
        sm.delete_endpoint_config(EndpointConfigName=config_name)
        print("  deleted endpoint config")
    for name in models:
        sm.delete_model(ModelName=name)
        print(f"  deleted model {name}")


def stop_notebook(sm, name: str, delete: bool, dry: bool) -> None:
    print(f"\n[SageMaker] notebook instance '{name}'")
    try:
        status = sm.describe_notebook_instance(NotebookInstanceName=name)["NotebookInstanceStatus"]
    except ClientError as exc:
        if _gone(exc):
            print("  not found")
            return
        raise
    print(f"  status: {status}")
    if dry:
        return
    if status == "InService":
        sm.stop_notebook_instance(NotebookInstanceName=name)
        print("  stop requested (takes ~1-2 min)")
        if delete:
            sm.get_waiter("notebook_instance_stopped").wait(NotebookInstanceName=name)
    if delete:
        sm.delete_notebook_instance(NotebookInstanceName=name)
        print("  delete requested")


def delete_lambda(lam, function: str, delete_function: bool, dry: bool) -> None:
    print(f"\n[Lambda] function '{function}'")
    try:
        url = lam.get_function_url_config(FunctionName=function)["FunctionUrl"]
        print(f"  function URL: {url}")
        if not dry:
            lam.delete_function_url_config(FunctionName=function)
            print("  deleted function URL")
    except ClientError as exc:
        if not _gone(exc):
            raise
        print("  no function URL")
    if delete_function and not dry:
        try:
            lam.delete_function(FunctionName=function)
            print("  deleted function")
        except ClientError as exc:
            if not _gone(exc):
                raise
            print("  function not found")


def handle_ec2(ec2, instance_id: str, action: str, dry: bool) -> None:
    print(f"\n[EC2] instance {instance_id} -> {action}")
    try:
        inst = ec2.describe_instances(InstanceIds=[instance_id])["Reservations"][0]["Instances"][0]
    except ClientError as exc:
        if _gone(exc):
            print("  not found")
            return
        raise
    print(f"  state: {inst['State']['Name']} | type: {inst['InstanceType']}")
    if dry:
        return
    if action == "terminate":
        ec2.terminate_instances(InstanceIds=[instance_id])
    else:
        ec2.stop_instances(InstanceIds=[instance_id])
    print(f"  {action} requested")


def verify(region: str) -> None:
    """List anything that could still bill in this region."""
    sm = boto3.client("sagemaker", region_name=region)
    ec2 = boto3.client("ec2", region_name=region)
    lam = boto3.client("lambda", region_name=region)
    print(f"\n========== Remaining resources in {region} ==========")
    print("SageMaker endpoints  :", [e["EndpointName"] + ":" + e["EndpointStatus"]
                                     for e in sm.list_endpoints()["Endpoints"]] or "none")
    print("SageMaker notebooks  :", [n["NotebookInstanceName"] + ":" + n["NotebookInstanceStatus"]
                                     for n in sm.list_notebook_instances()["NotebookInstances"]]
          or "none")
    print("Training jobs running:", [j["TrainingJobName"] for j in sm.list_training_jobs(
        StatusEquals="InProgress")["TrainingJobSummaries"]] or "none")
    running = [i["InstanceId"] + ":" + i["State"]["Name"]
               for r in ec2.describe_instances(Filters=[{"Name": "instance-state-name",
                                                         "Values": ["pending", "running"]}])["Reservations"]
               for i in r["Instances"]]
    print("EC2 running          :", running or "none")
    urls = []
    for fn in lam.list_functions()["Functions"]:
        try:
            urls.append(lam.get_function_url_config(FunctionName=fn["FunctionName"])["FunctionUrl"])
        except ClientError:
            pass
    print("Lambda function URLs :", urls or "none")
    print("Elastic IPs          :", [a.get("PublicIp") for a in ec2.describe_addresses()["Addresses"]]
          or "none")


def main() -> None:
    p = argparse.ArgumentParser(description="PropVal AWS teardown")
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--endpoint", default="propval-hgb-serverless")
    p.add_argument("--lambda-function", default="propval-proxy")
    p.add_argument("--keep-lambda-function", action="store_true",
                   help="Only remove the Function URL, keep the function itself")
    p.add_argument("--ec2-instance-id")
    p.add_argument("--ec2-action", choices=["stop", "terminate"], default="stop")
    p.add_argument("--notebook", default="propval-notebook")
    p.add_argument("--delete-notebook", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()

    sm = boto3.client("sagemaker", region_name=a.region)
    delete_sagemaker(sm, a.endpoint, a.dry_run)
    stop_notebook(sm, a.notebook, a.delete_notebook, a.dry_run)
    delete_lambda(boto3.client("lambda", region_name=a.region), a.lambda_function,
                  not a.keep_lambda_function, a.dry_run)
    if a.ec2_instance_id:
        handle_ec2(boto3.client("ec2", region_name=a.region), a.ec2_instance_id,
                   a.ec2_action, a.dry_run)
    verify(a.region)


if __name__ == "__main__":
    main()
