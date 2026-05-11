import sys
from twelvedata import TDClient
import pandas as pd

API_KEY = "579690cbb2754b9db04c40ebb9815331"
td = TDClient(apikey=API_KEY)

# Maximale History abrufen
print("Lade maximale QQQ 15min History...")
df = td.time_series(
    symbol="QQQ",
    interval="15min",
    outputsize=5000,
    start_date="2020-01-01",
    end_date="2026-05-08",
).as_pandas()

print(f"Bars: {len(df)}")
print(f"Aeltester Bar: {df.index[-1]}")
print(f"Neuester Bar:  {df.index[0]}")
print()

# In Cache speichern
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df.sort_index()
df.to_parquet("data/cache/NAS100_15m_twelve.parquet")
print("Gespeichert: data/cache/NAS100_15m_twelve.parquet")
print()

# Wie viele Handelstage?
days = df.index.normalize().nunique()
print(f"Handelstage: {days}")
print(f"Bars pro Tag: {len(df)/days:.0f}")