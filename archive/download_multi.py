import sys
from twelvedata import TDClient
import pandas as pd
from pathlib import Path
import time

API_KEY = "579690cbb2754b9db04c40ebb9815331"
td      = TDClient(apikey=API_KEY)
CACHE   = Path("data/cache")
CACHE.mkdir(exist_ok=True)

# 15 Symbole — Indizes, Sektoren, Rohstoffe
SYMBOLE = [
    "QQQ",   # Nasdaq 100
    "SPY",   # S&P 500
    "IWM",   # Russell 2000
    "DIA",   # Dow Jones
    "XLK",   # Tech
    "XLE",   # Energy
    "XLF",   # Financials
    "XLV",   # Healthcare
    "XLI",   # Industrials
    "GLD",   # Gold
    "SLV",   # Silver
    "USO",   # Oil
    "TLT",   # Bonds (20yr)
    "EFA",   # International
    "EEM",   # Emerging Markets
]

periods = [
    ("2024-01-01", "2024-12-31"),
    ("2023-01-01", "2023-12-31"),
    ("2022-01-01", "2022-12-31"),
    ("2021-01-01", "2021-12-31"),
    ("2025-01-01", "2026-05-08"),
]

for ticker in SYMBOLE:
    print(f"\nLade {ticker}...")
    all_dfs = []

    for start, end in periods:
        print(f"  {start}...", end=" ")
        try:
            df = td.time_series(
                symbol=ticker,
                interval="1day",   # Daily zuerst -- zuverlaessiger
                outputsize=5000,
                start_date=start,
                end_date=end,
            ).as_pandas()

            if len(df) > 0:
                print(f"{len(df)} Bars")
                all_dfs.append(df)
            else:
                print("leer")
            time.sleep(12)   # Rate Limit: 5 req/min kostenlos

        except Exception as e:
            print(f"Fehler: {e}")
            time.sleep(30)

    if all_dfs:
        combined = pd.concat(all_dfs)
        combined = combined[~combined.index.duplicated()].sort_index()
        combined.columns = [c.capitalize() for c in combined.columns]
        combined.index.name = "Date"
        out = CACHE / f"{ticker}_1d.parquet"
        combined.to_parquet(out)
        print(f"  -> {len(combined)} Bars gespeichert")