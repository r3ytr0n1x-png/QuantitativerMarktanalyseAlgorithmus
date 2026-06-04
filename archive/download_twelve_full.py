import sys
from twelvedata import TDClient
import pandas as pd
from pathlib import Path
import time

API_KEY = "579690cbb2754b9db04c40ebb9815331"
td = TDClient(apikey=API_KEY)

CACHE = Path("data/cache")
all_dfs = []

# Lade in 5000-Bar Chunks rueckwaerts
periods = [
    ("2024-01-01", "2024-12-31"),
    ("2023-01-01", "2023-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2021-01-01", "2021-12-31"),
    ("2025-01-01", "2026-05-08"),
]

for start, end in periods:
    print(f"Lade {start} bis {end}...", end=" ")
    try:
        df = td.time_series(
            symbol="QQQ",
            interval="15min",
            outputsize=5000,
            start_date=start,
            end_date=end,
        ).as_pandas()

        if len(df) > 0:
            print(f"{len(df)} Bars  {df.index[-1].date()} bis {df.index[0].date()}")
            all_dfs.append(df)
        else:
            print("Keine Daten")

        time.sleep(15)  # Rate Limit: kostenlos = 8 Calls/Minute

    except Exception as e:
        print(f"Fehler: {e}")
        time.sleep(30)

if all_dfs:
    combined = pd.concat(all_dfs)
    combined = combined[~combined.index.duplicated()]
    combined = combined.sort_index()
    combined.columns = [c.capitalize() for c in combined.columns]
    combined.index.name = "Date"

    out = CACHE / "NAS100_15m_full.parquet"
    combined.to_parquet(out)
    print(f"\nGesamt: {len(combined)} Bars")
    print(f"Von:    {combined.index[0].date()}")
    print(f"Bis:    {combined.index[-1].date()}")
    print(f"Gespeichert: {out}")
else:
    print("Keine Daten geladen")