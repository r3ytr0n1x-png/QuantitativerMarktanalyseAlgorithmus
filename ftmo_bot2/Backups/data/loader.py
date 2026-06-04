"""
Data Loader
============
Einfacher Parquet-Loader. Keine externe Abhängigkeit außer pandas.
Gibt immer saubere OHLCV DataFrames zurück.
"""

from __future__ import annotations
import pandas as pd
from pathlib import Path

CACHE = Path(__file__).parent.parent.parent / "ftmo_bot1" / "ftmo_bot" / "data" / "cache"


def load(filename: str, start: str = "2021-01-01") -> pd.DataFrame:
    """
    Lädt Parquet aus Cache, normalisiert Index, filtert ab start.
    Gibt OHLCV DataFrame zurück — nie leer (wirft sonst ValueError).
    """
    path = CACHE / filename
    if not path.exists():
        raise FileNotFoundError(f"Nicht gefunden: {path}")

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)

    # Spalten normalisieren
    rename = {}
    for col in df.columns:
        cl = col.lower().strip()
        if cl == "open":    rename[col] = "Open"
        elif cl == "high":  rename[col] = "High"
        elif cl == "low":   rename[col] = "Low"
        elif cl == "close": rename[col] = "Close"
        elif cl in ("vol", "volume"): rename[col] = "Volume"
    df = df.rename(columns=rename)

    needed = ["Open", "High", "Low", "Close"]
    for col in needed:
        if col not in df.columns:
            raise ValueError(f"Spalte fehlt: {col}")

    df = df[df.index >= start].dropna(subset=needed)
    df = df[~df.index.duplicated()].sort_index()

    if df.empty:
        raise ValueError(f"Keine Daten ab {start}")

    return df
