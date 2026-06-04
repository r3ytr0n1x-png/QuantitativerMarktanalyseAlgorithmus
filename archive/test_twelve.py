import sys
sys.path.insert(0, '.')
from twelvedata import TDClient

API_KEY = "579690cbb2754b9db04c40ebb9815331"

td = TDClient(apikey=API_KEY)

df = td.time_series(
    symbol="QQQ",
    interval="15min",
    outputsize=5000
).as_pandas()

print(f"Bars: {len(df)}")
print(f"Von:  {df.index[-1]}")
print(f"Bis:  {df.index[0]}")
print(df.head(3))