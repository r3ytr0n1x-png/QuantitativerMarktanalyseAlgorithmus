import sys
from twelvedata import TDClient
import pandas as pd
from pathlib import Path
import time

API_KEY = "579690cbb2754b9db04c40ebb9815331"
td = TDClient(apikey=API_KEY)

CACHE = Path("data/cache")
CACHE.mkdir(exist_ok=True)

# Zusaetzliche Symbole
SYMBOLE = {
    "SPY":  "SP500",
    "GLD":  "XAUUSD",
    "AAPL": "AAPL",
    "MSFT": "MSFT",
}

periods = [
    ("2024-01-01", "2024-12-31"),
    ("2023-01-01", "2023-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2021-01-01", "2021-12-31"),
    ("2025-01-01", "2026-05-08"),
]

for ticker, name in SYMBOLE.items():
    print(f"\nLade {name} ({ticker})...")
    all_dfs = []

    for start, end in periods:
        print(f"  {start}...", end=" ")
        try:
            df = td.time_series(
                symbol=ticker,
                interval="15min",
                outputsize=5000,
                start_date=start,
                end_date=end,
            ).as_pandas()
            if len(df) > 0:
                print(f"{len(df)} Bars")
                all_dfs.append(df)
            else:
                print("leer")
            time.sleep(15)
        except Exception as e:
            print(f"Fehler: {e}")
            time.sleep(30)

    if all_dfs:
        combined = pd.concat(all_dfs)
        combined = combined[~combined.index.duplicated()].sort_index()
        combined.columns = [c.capitalize() for c in combined.columns]
        combined.index.name = "Date"
        out = CACHE / f"{name}_15m_full.parquet"
        combined.to_parquet(out)
        print(f"  Gespeichert: {len(combined)} Bars -> {out.name}")