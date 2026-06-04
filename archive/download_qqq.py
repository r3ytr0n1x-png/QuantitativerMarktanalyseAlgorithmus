import boto3
import pandas as pd
import gzip
import io
from pathlib import Path
from botocore.config import Config
from datetime import datetime, timedelta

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

# Schaue welche Jahre verfuegbar sind
print("=== Verfuegbare Jahre fuer minute_aggs ===")
for prefix in ["us_stocks_sip/minute_aggs_v1/", "us_indices/minute_aggs_v1/"]:
    result = s3.list_objects_v2(
        Bucket="flatfiles",
        Prefix=prefix,
        Delimiter="/",
    )
    years = [p["Prefix"].split("/")[-2] for p in result.get("CommonPrefixes", [])]
    print(f"\n{prefix}")
    print(f"  Jahre: {years}")

# Eine Beispieldatei laden und QQQ pruefen
print("\n=== Lade Beispieldatei (2024-01-02) ===")
key = "us_stocks_sip/minute_aggs_v1/2024/01/2024-01-02.csv.gz"
try:
    obj = s3.get_object(Bucket="flatfiles", Key=key)
    with gzip.open(io.BytesIO(obj["Body"].read()), "rt") as f:
        df = pd.read_csv(f)
    print(f"Spalten: {list(df.columns)}")
    print(f"Symbole Beispiel: {df['ticker'].unique()[:10] if 'ticker' in df.columns else 'kein ticker'}")
    print(f"Rows: {len(df)}")

    # QQQ filtern
    if "ticker" in df.columns:
        qqq = df[df["ticker"] == "QQQ"]
        print(f"\nQQQ Rows: {len(qqq)}")
        if len(qqq) > 0:
            print(qqq.head(5).to_string())
except Exception as e:
    print(f"Fehler: {e}")