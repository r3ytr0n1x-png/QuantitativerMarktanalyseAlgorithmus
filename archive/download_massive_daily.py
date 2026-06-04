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

# Teste ob day_aggs zugaenglich ist
print("Teste Zugriff auf day_aggs...")
key = "us_stocks_sip/day_aggs_v1/2024/01/2024-01-02.csv.gz"
try:
    obj = s3.get_object(Bucket="flatfiles", Key=key)
    with gzip.open(io.BytesIO(obj["Body"].read()), "rt") as f:
        df = pd.read_csv(f)
    print(f"Zugriff OK! Spalten: {list(df.columns)}")
    print(f"Symbole: {df['ticker'].unique()[:5] if 'ticker' in df.columns else '?'}")
    qqq = df[df["ticker"] == "QQQ"] if "ticker" in df.columns else df
    print(f"QQQ Rows: {len(qqq)}")
    print(qqq.to_string())
except Exception as e:
    print(f"Fehler: {e}")