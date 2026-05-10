"""
Data Manager — Lokaler Historien-Cache
=======================================
Lädt historische OHLCV-Daten einmalig herunter und speichert sie
lokal als Parquet-Dateien. Danach liest der Backtester immer lokal —
kein Internet nötig, keine Rate-Limits, blitzschnell.

Verwendung (einmalig ausführen):
    python data/data_manager.py --download
    python data/data_manager.py --download --years 10

Danach im Backtesting:
    from data.data_manager import load

    df = load('NAS100', '1d')   # lädt aus Cache, fällt auf yfinance zurück
    df = load('XAUUSD', '1h')
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from datetime import date, timedelta
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))

log = logging.getLogger(__name__)

# Verzeichnis für Cache-Dateien
CACHE_DIR = Path(__file__).parent / "cache"

# Symbole die wir cachen — mit yfinance-Ticker und Anzeigename
SYMBOLS = {
    # Indizes
    "NAS100":  {"ticker": "QQQ",      "desc": "Nasdaq 100 (QQQ ETF)"},
    "SP500":   {"ticker": "^GSPC",    "desc": "S&P 500"},
    "DAX":     {"ticker": "^GDAXI",   "desc": "DAX 40"},
    "DOW":     {"ticker": "^DJI",     "desc": "Dow Jones"},
    # Rohstoffe
    "XAUUSD":  {"ticker": "GC=F",     "desc": "Gold Futures"},
    "XAGUSD":  {"ticker": "SI=F",     "desc": "Silver Futures"},
    "USOIL":   {"ticker": "CL=F",     "desc": "Crude Oil WTI"},
    "NATGAS":  {"ticker": "NG=F",     "desc": "Natural Gas"},
    # Forex
    "EURUSD":  {"ticker": "EURUSD=X", "desc": "EUR/USD"},
    "GBPUSD":  {"ticker": "GBPUSD=X", "desc": "GBP/USD"},
    "USDJPY":  {"ticker": "USDJPY=X", "desc": "USD/JPY"},
    "USDCHF":  {"ticker": "USDCHF=X", "desc": "USD/CHF"},
    "AUDUSD":  {"ticker": "AUDUSD=X", "desc": "AUD/USD"},
    "USDCAD":  {"ticker": "USDCAD=X", "desc": "USD/CAD"},
    # Sektor-ETFs (für Almanac Sektor-Plays)
    "XLK":     {"ticker": "XLK",      "desc": "Tech ETF"},
    "XLF":     {"ticker": "XLF",      "desc": "Financials ETF"},
    "XLE":     {"ticker": "XLE",      "desc": "Energy ETF"},
    "GLD":     {"ticker": "GLD",      "desc": "Gold ETF"},
    "XBI":     {"ticker": "XBI",      "desc": "Biotech ETF"},
}

# Timeframes die wir herunterladen
TIMEFRAMES = {
    "1d":  {"interval": "1d",  "years": 10, "desc": "Daily (10 Jahre)"},
    "1h":  {"interval": "1h",  "years": 2,  "desc": "Hourly (2 Jahre, yfinance-Limit)"},
    "15m": {"interval": "15m", "years": 1,  "desc": "15min (60 Tage, yfinance-Limit)"},
    "5m":  {"interval": "5m",  "years": 0,  "desc": "5min (60 Tage, yfinance-Limit)"},
}


# ---------------------------------------------------------------------------
# Cache-Pfade
# ---------------------------------------------------------------------------

def cache_path(symbol: str, timeframe: str) -> Path:
    return CACHE_DIR / f"{symbol}_{timeframe}.parquet"


def cache_exists(symbol: str, timeframe: str) -> bool:
    p = cache_path(symbol, timeframe)
    return p.exists() and p.stat().st_size > 1000


def cache_age_days(symbol: str, timeframe: str) -> float:
    p = cache_path(symbol, timeframe)
    if not p.exists():
        return float("inf")
    mtime = p.stat().st_mtime
    return (date.today().toordinal() - date.fromtimestamp(mtime).toordinal())


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

def download_symbol(
    symbol: str,
    timeframe: str = "1d",
    years: Optional[int] = None,
    force: bool = False,
) -> Optional[pd.DataFrame]:
    """
    Lädt OHLCV-Daten für ein Symbol via yfinance und speichert sie lokal.
    Überspringt den Download wenn Cache aktuell ist (außer force=True).
    """
    try:
        import yfinance as yf
    except ImportError:
        print("  ✗ yfinance nicht installiert. Bitte: pip install yfinance")
        return None

    if symbol not in SYMBOLS:
        print(f"  ✗ Unbekanntes Symbol: {symbol}")
        return None

    tf_cfg = TIMEFRAMES.get(timeframe, {"interval": timeframe, "years": 5})
    max_years = years or tf_cfg.get("years", 5)
    ticker = SYMBOLS[symbol]["ticker"]

    # yfinance-Limits beachten
    if timeframe in ("1h", "60m"):
        max_years = min(max_years, 2)
    elif timeframe in ("15m", "30m"):
        max_years = min(max_years, 0.16)   # ~60 Tage
    elif timeframe in ("5m", "1m"):
        max_years = min(max_years, 0.16)

    # Nicht neu laden wenn Cache frisch genug ist
    stale_days = 1 if timeframe in ("1h","15m","5m") else 3
    if not force and cache_exists(symbol, timeframe):
        age = cache_age_days(symbol, timeframe)
        if age <= stale_days:
            print(f"  ✓ {symbol:8s} {timeframe:4s}  Cache aktuell ({age:.0f} Tage alt) — übersprungen")
            return load(symbol, timeframe)

    start = (date.today() - timedelta(days=int(max_years * 365))).isoformat()
    end   = date.today().isoformat()

    print(f"  ↓ {symbol:8s} ({ticker:12s}) {timeframe:4s}  {start} → {end} ...", end="", flush=True)

    try:
        df = yf.download(
            ticker,
            start=start,
            end=end,
            interval=tf_cfg.get("interval", timeframe),
            auto_adjust=True,
            progress=False,
            multi_level_index=False,
        )

        if df.empty:
            print(f"  KEINE DATEN (Ticker ungültig oder Markt nicht aktiv)")
            return None

        # Spalten normalisieren
        df.columns = [c.capitalize() for c in df.columns]
        df.index.name = "Date"
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

        # Speichern
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path(symbol, timeframe))

        print(f"  {len(df):5d} Bars  {df.index[0].date()} → {df.index[-1].date()}  ✓")
        return df

    except Exception as e:
        print(f"  FEHLER: {e}")
        return None


def download_all(
    symbols: Optional[list] = None,
    timeframes: Optional[list] = None,
    years: int = 10,
    force: bool = False,
) -> dict:
    """
    Lädt alle Symbole und Timeframes herunter.
    Gibt {symbol_tf: DataFrame} zurück.
    """
    syms = symbols or list(SYMBOLS.keys())
    tfs  = timeframes or ["1d", "1h"]

    results = {}
    total   = len(syms) * len(tfs)
    done    = 0

    print(f"\nDaten-Download: {len(syms)} Symbole × {len(tfs)} Timeframes = {total} Kombinationen")
    print(f"Ziel: {CACHE_DIR.resolve()}\n")

    for sym in syms:
        for tf in tfs:
            df = download_symbol(sym, tf, years=years, force=force)
            if df is not None:
                results[f"{sym}_{tf}"] = df
            done += 1

    print(f"\n✓ Fertig: {len(results)}/{total} erfolgreich heruntergeladen")
    print(f"  Cache-Verzeichnis: {CACHE_DIR.resolve()}")
    _print_cache_summary()
    return results


# ---------------------------------------------------------------------------
# Laden
# ---------------------------------------------------------------------------

def load(
    symbol: str,
    timeframe: str = "1d",
    start: Optional[str] = None,
    end:   Optional[str] = None,
    auto_download: bool = True,
) -> pd.DataFrame:
    """
    Lädt OHLCV-Daten — zuerst aus lokalem Cache, dann via yfinance.

    Parameters
    ----------
    symbol     : z.B. "NAS100", "XAUUSD", "EURUSD"
    timeframe  : "1d", "1h", "15m", "5m"
    start      : "YYYY-MM-DD" Filter (optional)
    end        : "YYYY-MM-DD" Filter (optional)
    auto_download : Falls kein Cache → automatisch herunterladen?
    """
    # 1. Cache vorhanden?
    if cache_exists(symbol, timeframe):
        df = pd.read_parquet(cache_path(symbol, timeframe))
        df.index = pd.to_datetime(df.index)
    elif auto_download:
        log.info(f"Kein Cache für {symbol}/{timeframe} — lade herunter...")
        df = download_symbol(symbol, timeframe)
        if df is None:
            raise ValueError(f"Konnte {symbol}/{timeframe} nicht laden.")
    else:
        raise FileNotFoundError(
            f"Kein Cache für {symbol}/{timeframe}. "
            f"Bitte zuerst: python data/data_manager.py --download"
        )

    # 2. Zeitfilter
    if start:
        df = df[df.index >= pd.Timestamp(start)]
    if end:
        df = df[df.index <= pd.Timestamp(end)]

    if df.empty:
        raise ValueError(f"Keine Daten für {symbol}/{timeframe} im Zeitraum {start}–{end}")

    return df


def load_multi(
    symbols: list[str],
    timeframe: str = "1d",
    start: Optional[str] = None,
    end:   Optional[str] = None,
) -> dict[str, pd.DataFrame]:
    """Lädt mehrere Symbole auf einmal."""
    return {sym: load(sym, timeframe, start=start, end=end) for sym in symbols}


# ---------------------------------------------------------------------------
# Cache-Verwaltung
# ---------------------------------------------------------------------------

def cache_status() -> pd.DataFrame:
    """Zeigt Status aller gecachten Dateien."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted(CACHE_DIR.glob("*.parquet")):
        parts = f.stem.rsplit("_", 1)
        if len(parts) != 2:
            continue
        sym, tf = parts
        try:
            df = pd.read_parquet(f)
            rows.append({
                "Symbol":    sym,
                "Timeframe": tf,
                "Bars":      len(df),
                "Von":       str(df.index[0].date()) if len(df) else "—",
                "Bis":       str(df.index[-1].date()) if len(df) else "—",
                "Alter (Tage)": cache_age_days(sym, tf),
                "Größe":     f"{f.stat().st_size / 1024:.0f} KB",
            })
        except Exception:
            pass

    if not rows:
        return pd.DataFrame(columns=["Symbol","Timeframe","Bars","Von","Bis","Alter (Tage)","Größe"])
    return pd.DataFrame(rows)


def _print_cache_summary():
    df = cache_status()
    if df.empty:
        print("  (noch kein Cache vorhanden)")
        return
    print("\nCache-Status:")
    print(df.to_string(index=False))


def update_cache(symbols: Optional[list] = None, timeframes: Optional[list] = None):
    """Aktualisiert veraltete Cache-Einträge (älter als 3 Tage bei Daily)."""
    syms = symbols or list(SYMBOLS.keys())
    tfs  = timeframes or ["1d", "1h"]
    print("Aktualisiere veraltete Cache-Einträge...")
    for sym in syms:
        for tf in tfs:
            age = cache_age_days(sym, tf)
            stale = 1 if tf in ("1h","15m") else 3
            if age > stale:
                download_symbol(sym, tf)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    parser = argparse.ArgumentParser(
        description="FTMO Bot — Historischen Daten-Cache verwalten"
    )
    parser.add_argument("--download",   action="store_true",
                        help="Alle Symbole herunterladen")
    parser.add_argument("--update",     action="store_true",
                        help="Veraltete Cache-Einträge aktualisieren")
    parser.add_argument("--status",     action="store_true",
                        help="Cache-Status anzeigen")
    parser.add_argument("--symbols",    default=None,
                        help="Kommagetrennte Symbole, z.B. NAS100,XAUUSD")
    parser.add_argument("--timeframes", default="1d,1h",
                        help="Kommagetrennte Timeframes (default: 1d,1h)")
    parser.add_argument("--years",      default=10, type=int,
                        help="Wie viele Jahre Daily-Daten (default: 10)")
    parser.add_argument("--force",      action="store_true",
                        help="Cache ignorieren und neu laden")
    args = parser.parse_args()

    syms = [s.strip() for s in args.symbols.split(",")] if args.symbols else None
    tfs  = [t.strip() for t in args.timeframes.split(",")]

    if args.status:
        _print_cache_summary()

    elif args.update:
        update_cache(syms, tfs)

    elif args.download:
        download_all(
            symbols=syms,
            timeframes=tfs,
            years=args.years,
            force=args.force,
        )

    else:
        parser.print_help()
        print("\nBeispiele:")
        print("  python data/data_manager.py --download")
        print("  python data/data_manager.py --download --symbols NAS100,XAUUSD --years 10")
        print("  python data/data_manager.py --download --timeframes 1d,1h,15m")
        print("  python data/data_manager.py --status")
        print("  python data/data_manager.py --update")
