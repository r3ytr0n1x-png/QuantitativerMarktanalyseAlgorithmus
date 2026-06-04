import sys
import boto3
import pandas as pd
import gzip
import io
from pathlib import Path
from botocore.config import Config

ACCESS_KEY = "4f6d919a-8a8b-49be-9b59-6ac9d2af0c48"
SECRET_KEY = "FNt8j1820nYupoFFAMe4QXAKwKo346IF"
CACHE      = Path("data/cache")
CACHE.mkdir(exist_ok=True)

s3 = boto3.client(
    "s3",
    endpoint_url="https://files.massive.com",
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
    config=Config(signature_version="s3v4"),
)

print("=== Verfuegbare Kategorien ===")
for prefix in ["us_indices", "us_stocks_sip", "global_forex"]:
    try:
        paginator = s3.get_paginator("list_objects_v2")
        pages = paginator.paginate(Bucket="flatfiles", Prefix=prefix, PaginationConfig={"MaxItems": 5})
        print(f"\n{prefix}:")
        for page in pages:
            for obj in page.get("Contents", []):
                print(f"  {obj['Key']}")
    except Exception as e:
        print(f"  Fehler: {e}")