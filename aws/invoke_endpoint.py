"""
Verify the SageMaker Serverless endpoint with boto3 (Task 6 evidence).

Runs anywhere with AWS credentials: the SageMaker notebook terminal,
AWS CloudShell, or EC2 with the instance role. Standard library + boto3 only.

    python aws/invoke_endpoint.py --region ap-south-1 --endpoint propval-hgb-serverless
"""

import argparse
import json
import time

import boto3
from botocore.config import Config

SAMPLE = {"MedInc": 8.3252, "HouseAge": 41.0, "AveRooms": 6.984127, "AveBedrms": 1.02381,
          "Population": 322.0, "AveOccup": 2.555556, "Latitude": 37.88, "Longitude": -122.23}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--endpoint", default="propval-hgb-serverless")
    p.add_argument("--repeat", type=int, default=3, help="calls to make (1st may be cold)")
    args = p.parse_args()

    sm = boto3.client("sagemaker", region_name=args.region)
    desc = sm.describe_endpoint(EndpointName=args.endpoint)
    cfg = sm.describe_endpoint_config(EndpointConfigName=desc["EndpointConfigName"])
    serverless = cfg["ProductionVariants"][0].get("ServerlessConfig", {})
    print(f"Endpoint: {args.endpoint} | region: {args.region} | status: {desc['EndpointStatus']}"
          f" | serverless: {serverless}")

    # 90 s read timeout: the first call after idle includes the serverless cold start
    runtime = boto3.client("sagemaker-runtime", region_name=args.region,
                           config=Config(read_timeout=90, retries={"max_attempts": 2}))
    payload = json.dumps({"instances": [SAMPLE]})
    print(f"Payload: {payload}")
    for i in range(1, args.repeat + 1):
        started = time.perf_counter()
        resp = runtime.invoke_endpoint(EndpointName=args.endpoint,
                                       ContentType="application/json",
                                       Accept="application/json", Body=payload)
        elapsed = (time.perf_counter() - started) * 1000
        print(f"call {i}: {json.loads(resp['Body'].read())}  [{elapsed:.0f} ms]")


if __name__ == "__main__":
    main()
