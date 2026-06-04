import boto3
from botocore.config import Config

ACCESS_KEY = "4f6d919a-8a8b-49be-9b59-6ac9d2af0c48"
SECRET_KEY = "FNt8j1820nYupoFFAMe4QXAKwKo346IF"

s3 = boto3.client(
    "s3",
    endpoint_url="https://files.massive.com",
    aws_access_key_id=ACCESS_KEY,
    aws_secret_access_key=SECRET_KEY,
    config=Config(signature_version="s3v4"),
)

print("=== Alle verfuegbaren Datentypen ===")
for prefix in ["us_stocks_sip/", "us_indices/", "global_forex/"]:
    result = s3.list_objects_v2(
        Bucket="flatfiles",
        Prefix=prefix,
        Delimiter="/",
    )
    print(f"\n{prefix}")
    for p in result.get("CommonPrefixes", []):
        print(f"  {p['Prefix']}")