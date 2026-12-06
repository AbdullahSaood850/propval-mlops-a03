"""
Print the latest CloudWatch log lines of the SageMaker endpoint container.
Use it when invoke_endpoint fails ("could not get a response" / ModelError).

    python aws/endpoint_logs.py --region ap-south-1 --endpoint propval-hgb-serverless
"""

import argparse

import boto3
from botocore.exceptions import ClientError


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="ap-south-1")
    p.add_argument("--endpoint", default="propval-hgb-serverless")
    p.add_argument("--lines", type=int, default=60, help="lines per log stream")
    p.add_argument("--streams", type=int, default=2, help="most recent streams to show")
    args = p.parse_args()

    logs = boto3.client("logs", region_name=args.region)
    group = f"/aws/sagemaker/Endpoints/{args.endpoint}"
    try:
        streams = logs.describe_log_streams(logGroupName=group, orderBy="LastEventTime",
                                            descending=True, limit=args.streams)["logStreams"]
    except ClientError as exc:
        print(f"Cannot read log group {group}: {exc}")
        print("ResourceNotFoundException here means the container never started/logged.")
        return
    if not streams:
        print(f"No log streams yet in {group}")
    for s in streams:
        print("=" * 25, s["logStreamName"])
        events = logs.get_log_events(logGroupName=group, logStreamName=s["logStreamName"],
                                     limit=args.lines, startFromHead=False)["events"]
        for e in events:
            print(e["message"].rstrip())


if __name__ == "__main__":
    main()
