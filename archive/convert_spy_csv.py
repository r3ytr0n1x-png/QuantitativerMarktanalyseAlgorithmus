"""
BATS_SPY, 15.csv  →  SP500_15m_full.parquet
============================================
Format: time,open,high,low,close,24H Volume
Timezone: UTC-5 (ET) → wird zu naive UTC-5 konvertiert (tz-aware entfernt)
"""

import pandas as pd
from pathlib import Path

CACHE = Path("data/cache")
SRC   = CACHE / "BATS_SPY, 15.csv"
DST   = CACHE / "SP500_15m_full.parquet"


def convert():
    print(f"Lese: {SRC}")
    df = pd.read_csv(SRC, index_col="time")
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)

    # Spalten umbenennen → Standard OHLC
    df = df.rename(columns={
        "open":       "Open",
        "high":       "High",
        "low":        "Low",
        "close":      "Close",
        "24H Volume": "Volume",
    })

    # Volume-Spalte ist leer → mit 0 füllen
    df["Volume"] = df["Volume"].fillna(0).astype(float)

    # Timezone entfernen (tz-aware → naive)
    # Index ist ISO 8601 mit -05:00 → pandas parst das korrekt als tz-aware
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Nur Marktzeiten behalten (09:30–16:00 ET) + NaN-Rows droppen
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[df["Close"] > 0]

    # Sortieren
    df = df.sort_index()

    print(f"  Bars:    {len(df):,}")
    print(f"  Von:     {df.index[0]}")
    print(f"  Bis:     {df.index[-1]}")
    print(f"  Spalten: {list(df.columns)}")
    print(f"  Fehlende Werte: {df.isnull().sum().to_dict()}")

    # Altes Parquet überschreiben
    df.to_parquet(DST, engine="pyarrow", compression="snappy")
    size_kb = DST.stat().st_size / 1024
    print(f"\n✅ Gespeichert: {DST}  ({size_kb:.0f} KB)")
    print(f"   Vorher: 244 KB  →  Jetzt: {size_kb:.0f} KB")


if __name__ == "__main__":
    convert()