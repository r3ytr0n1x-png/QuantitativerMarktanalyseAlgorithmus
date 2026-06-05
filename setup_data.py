"""
Data Setup Script
==================
Lädt historische Daten für den Algorithmus.

Quellen (in Reihenfolge):
  1. yfinance (Daily Daten — zuverlässig)
  2. TradingView CSV Import (15min — empfohlen für Intraday)

Usage:
    python setup_data.py            # Daily Daten laden (sofort nutzbar)
    python setup_data.py --tv       # Anleitung für TV 15min Export

Für vollständige 15min Backtests:
    → TradingView Export Anleitung unten
"""

import sys
import argparse
import pandas as pd
import numpy as np
from pathlib import Path

CACHE = Path("ftmo_bot2/data/cache")
CACHE.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Indikatoren (minimal — für Demo-Backtest)
# ---------------------------------------------------------------------------

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    # ATR
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    # SMA
    df["SMA50"]  = close.rolling(50).mean()
    df["SMA200"] = close.rolling(200).mean()

    return df


# ---------------------------------------------------------------------------
# Source 1: yfinance Daily (zuverlässig)
# ---------------------------------------------------------------------------

def download_yfinance():
    try:
        import yfinance as yf
    except ImportError:
        print("  yfinance nicht installiert: pip install yfinance")
        return False

    DAILY_SYMBOLS = [
        ("GLD",   "GLD_1d.parquet"),
        ("SPY",   "SPY_1d.parquet"),
        ("QQQ",   "QQQ_1d.parquet"),
        ("GC=F",  "GC_1d.parquet"),
        ("^GSPC", "SP500_1d.parquet"),
    ]

    print("Downloading Daily Daten via yfinance...")
    success = 0
    for ticker, filename in DAILY_SYMBOLS:
        try:
            print(f"  {ticker}...", end=" ", flush=True)
            df = yf.download(
                ticker,
                start="2015-01-01",
                interval="1d",
                progress=False,
                multi_level_index=False,
            )
            if df.empty:
                print("keine Daten")
                continue

            df.columns = [c.capitalize() for c in df.columns]
            df.index.name = "Date"
            df = df[["Open","High","Low","Close","Volume"]].dropna()
            df = df[~df.index.duplicated()].sort_index()
            df.to_parquet(CACHE / filename)
            print(f"{len(df)} Bars → {filename} ✅")
            success += 1
        except Exception as e:
            print(f"Fehler: {e}")

    return success > 0


# ---------------------------------------------------------------------------
# Source 2: TradingView CSV Import
# ---------------------------------------------------------------------------

def import_tradingview_csv(csv_path: str, output_name: str) -> bool:
    path = Path(csv_path)
    if not path.exists():
        print(f"  Datei nicht gefunden: {csv_path}")
        return False

    try:
        df = pd.read_csv(path)
        time_col = df.columns[0]

        # Auto-detect timestamp format
        first = str(df[time_col].iloc[0]).strip()
        try:
            float(first)
            df[time_col] = pd.to_datetime(df[time_col], unit="s", utc=True)
            df[time_col] = df[time_col].dt.tz_localize(None)
        except ValueError:
            df[time_col] = pd.to_datetime(df[time_col], utc=True)
            df[time_col] = df[time_col].dt.tz_localize(None)

        df = df.set_index(time_col)
        df.index.name = "Date"

        rename = {}
        for col in df.columns:
            cl = col.lower()
            if "open"   in cl: rename[col] = "Open"
            elif "high"  in cl: rename[col] = "High"
            elif "low"   in cl: rename[col] = "Low"
            elif "close" in cl: rename[col] = "Close"
            elif "vol"   in cl: rename[col] = "Volume"
        df = df.rename(columns=rename)

        cols = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
        df = df[cols].dropna(subset=["Open","High","Low","Close"])
        df = df[~df.index.duplicated()].sort_index()

        out = CACHE / output_name
        df.to_parquet(out)
        print(f"  Importiert: {len(df)} Bars → {output_name} ✅")
        return True

    except Exception as e:
        print(f"  Import Fehler: {e}")
        return False


# ---------------------------------------------------------------------------
# Source 3: Sample Daten (Demo ohne echte Daten)
# ---------------------------------------------------------------------------

def generate_sample_data():
    """Generiert synthetische OHLCV Daten für Demo-Zwecke."""
    print("Generiere Demo-Daten (synthetisch)...")

    SAMPLES = [
        ("XAUUSD_15m_full.parquet", "15min", 25000, 1800.0, 0.002),
        ("SP500_15m_full.parquet",  "15min", 25000,  450.0, 0.001),
        ("NAS100_15m_full.parquet", "15min", 25000, 3500.0, 0.0015),
    ]

    for filename, freq, n_bars, start_price, volatility in SAMPLES:
        out = CACHE / filename
        if out.exists():
            print(f"  {filename} — bereits vorhanden, übersprungen")
            continue

        np.random.seed(42)
        dates = pd.date_range(
            start="2021-01-01",
            periods=n_bars,
            freq=freq,
        )
        # Nur Handelszeiten (Mo-Fr 09:00-22:00)
        dates = dates[dates.dayofweek < 5]
        n = len(dates)

        # Geometric Brownian Motion
        returns = np.random.normal(0.00005, volatility, n)
        price   = start_price * np.exp(np.cumsum(returns))

        noise  = price * volatility * 0.5
        high   = price + np.abs(np.random.normal(0, noise))
        low    = price - np.abs(np.random.normal(0, noise))
        open_  = price + np.random.normal(0, noise * 0.3)

        df = pd.DataFrame({
            "Open":   np.clip(open_,  low, high),
            "High":   high,
            "Low":    low,
            "Close":  price,
            "Volume": np.random.randint(1000, 50000, n).astype(float),
        }, index=dates)
        df.index.name = "Date"

        df.to_parquet(out)
        print(f"  {filename}: {len(df)} synthetische Bars ✅ (Demo only)")

    print()
    print("  ⚠️  Demo-Daten sind synthetisch — nur für Code-Tests geeignet.")
    print("  Für echte Backtests: TradingView CSV Export verwenden.")


# ---------------------------------------------------------------------------
# TradingView Anleitung
# ---------------------------------------------------------------------------

TV_GUIDE = """
TradingView CSV Export — Anleitung
=====================================

1. TradingView öffnen (kostenloser Account reicht für Daily)
   https://www.tradingview.com

2. Chart öffnen für gewünschtes Symbol:
   • XAUUSD (Gold 15min)   → Symbol: XAUUSD, Timeframe: 15
   • SPY (SP500 15min)     → Symbol: SPY, Timeframe: 15
   • QQQ (Nasdaq 15min)    → Symbol: QQQ, Timeframe: 15

3. Export: Chart Menü → "Export chart data..." → CSV

4. CSV importieren:
   python setup_data.py --import XAUUSD PFAD/ZUR/DATEI.csv

Empfohlene Symbole für maximale History:
   • CAPITALCOM:GOLD  (Gold, bis zu 10 Jahre auf 15min)
   • AMEX:SPY         (SP500 ETF)
   • NASDAQ:QQQ       (Nasdaq ETF)
"""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="FTMO Algo Bot — Data Setup"
    )
    parser.add_argument("--sample", action="store_true",
                        help="Generiere synthetische Demo-Daten")
    parser.add_argument("--tv", action="store_true",
                        help="TradingView Import Anleitung anzeigen")
    parser.add_argument("--import", dest="import_csv", nargs=2,
                        metavar=("SYMBOL", "CSV_PATH"),
                        help="TradingView CSV importieren: --import XAUUSD datei.csv")
    args = parser.parse_args()

    print("=" * 55)
    print("FTMO Algo Bot — Data Setup")
    print("=" * 55)
    print()

    if args.tv:
        print(TV_GUIDE)
        return

    if args.import_csv:
        symbol, csv_path = args.import_csv
        filename = f"{symbol}_15m_full.parquet"
        print(f"Importiere {symbol} von {csv_path}...")
        import_tradingview_csv(csv_path, filename)
        return

    if args.sample:
        generate_sample_data()
        return

    # Default: yfinance Daily + Sample für 15min
    print("Schritt 1: Daily Daten via yfinance")
    print("─" * 40)
    yf_ok = download_yfinance()

    print()
    print("Schritt 2: 15min Demo-Daten (synthetisch)")
    print("─" * 40)
    generate_sample_data()

    print()
    print("=" * 55)
    if yf_ok:
        print("✅ Setup abgeschlossen!")
    else:
        print("⚠️  Nur Demo-Daten verfügbar.")
    print()
    print("Backtest starten:")
    print("  cd ftmo_bot2")
    print("  python run.py")
    print()
    print("Für echte 15min Daten:")
    print("  python setup_data.py --tv")


if __name__ == "__main__":
    main()
