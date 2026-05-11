import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, '.')

CACHE  = Path("data/cache")
TV_DIR = Path("data/cache/tv")

# TV Unterordner -> (Symbol, pip_value)
SYMBOL_MAP = {
    "QQQ":    ("QQQ",    100.0),
    "SPY":    ("SPY",    100.0),
    "IWM":    ("IWM",    100.0),
    "GLD":    ("GLD",     10.0),
    "SLV":    ("SLV",     10.0),
    "EFA":    ("EFA",     10.0),
    "EEM":    ("EEM",     10.0),
    "BTCUSD": ("BTCUSD",   1.0),
    "EURUSD": ("EURUSD",  10.0),
    "GBPUSD": ("GBPUSD",  10.0),
    "USDJPY": ("USDJPY",  10.0),
    "NQ1!":   ("NQ",     100.0),
    "ES1!":   ("ES",     100.0),
    "GC1!":   ("GC",      10.0),
}

# Direkte CSV Dateien im Cache (nicht in Unterordnern)
DIRECT_FILES = {
    "CAPITALCOM_EURUSD, 15.csv":  ("EURUSD_15m.parquet", "15m"),
    "CAPITALCOM_EURUSD, 5.csv":   ("EURUSD_5m.parquet",  "5m"),
    "CAPITALCOM_GBPUSD, 15.csv":  ("GBPUSD_15m.parquet", "15m"),
    "CAPITALCOM_GBPUSD, 5.csv":   ("GBPUSD_5m.parquet",  "5m"),
    "CME_MINI_DL_NQ1!, 5.csv":    ("NQ_5m.parquet",      "5m"),
}


def parse_timestamp(series: pd.Series) -> pd.Series:
    first = str(series.iloc[0]).strip()
    try:
        float(first)
        result = pd.to_datetime(series, unit="s", utc=True)
        return result.dt.tz_localize(None)
    except ValueError:
        result = pd.to_datetime(series, utc=True)
        return result.dt.tz_localize(None)


def parse_csv(path: Path, timeframe: str = "1d") -> pd.DataFrame:
    df = pd.read_csv(path)
    if df.empty:
        return None
    time_col = df.columns[0]
    df[time_col] = parse_timestamp(df[time_col])
    df = df.set_index(time_col)
    df.index.name = "Date"
    if hasattr(df.index, "tz") and df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    # Nur Daily normalisieren
    if timeframe == "1d":
        df.index = df.index.normalize()
    rename = {}
    for col in df.columns:
        cl = col.lower().strip()
        if "open"   in cl: rename[col] = "Open"
        elif "high"  in cl: rename[col] = "High"
        elif "low"   in cl: rename[col] = "Low"
        elif "close" in cl: rename[col] = "Close"
        elif "vol"   in cl: rename[col] = "Volume"
    df = df.rename(columns=rename)
    cols = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
    if "Close" not in cols:
        return None
    df = df[cols].dropna(subset=["Open","High","Low","Close"])
    df = df[~df.index.duplicated()].sort_index()
    return df


def import_folder(folder: Path, symbol: str) -> pd.DataFrame:
    csvs = [f for f in folder.glob("*.csv") if "1D" in f.name]
    if not csvs:
        csvs = list(folder.glob("*.csv"))
    if not csvs:
        print(f"  Keine CSV gefunden")
        return None
    all_dfs = []
    for csv in csvs:
        try:
            df = parse_csv(csv, "1d")
            if df is not None:
                all_dfs.append(df)
        except Exception as e:
            print(f"  Fehler bei {csv.name}: {e}")
    if not all_dfs:
        return None
    combined = pd.concat(all_dfs)
    combined = combined[~combined.index.duplicated()].sort_index()
    return combined


# ---------------------------------------------------------------------------
# 1. TV Unterordner importieren (Daily)
# ---------------------------------------------------------------------------
print("TradingView Import — TV Unterordner (Daily)")
print("=" * 55)
imported = 0

if TV_DIR.exists():
    for folder in sorted(TV_DIR.iterdir()):
        if not folder.is_dir():
            continue
        folder_name = folder.name
        if folder_name not in SYMBOL_MAP:
            print(f"Unbekannt: {folder_name} — uebersprungen")
            continue
        symbol, pip_val = SYMBOL_MAP[folder_name]
        print(f"\n{folder_name} -> {symbol}:")
        df = import_folder(folder, symbol)
        if df is None or df.empty:
            print(f"  Keine Daten")
            continue
        out = CACHE / f"{symbol}_1d.parquet"
        df.to_parquet(out)
        print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
        print(f"  Gespeichert: {out.name}")
        imported += 1
else:
    print("TV Unterordner nicht gefunden — uebersprungen")

# ---------------------------------------------------------------------------
# 2. Direkte CSV Dateien im Cache (Intraday)
# ---------------------------------------------------------------------------
print()
print("Direkte CSV Dateien (Intraday)")
print("=" * 55)

for csv_name, (parquet_name, tf) in DIRECT_FILES.items():
    path = CACHE / csv_name
    if not path.exists():
        print(f"  ⚠ Nicht gefunden: {csv_name}")
        continue
    try:
        df = parse_csv(path, tf)
        if df is None or df.empty:
            print(f"  ⚠ Leer: {csv_name}")
            continue
        df.to_parquet(CACHE / parquet_name)
        print(f"  ✅ {parquet_name}: {len(df)} Bars  "
              f"{df.index[0].date()} bis {df.index[-1].date()}")
        imported += 1
    except Exception as e:
        print(f"  ❌ {csv_name}: {e}")

# ---------------------------------------------------------------------------
# Cache Status
# ---------------------------------------------------------------------------
print()
print("=" * 55)
print(f"Fertig: {imported} Dateien importiert")
print()
print("Cache Status:")
print(f"{'Symbol':<20} {'Bars':>6} {'Von':>12} {'Bis':>12}")
print("-" * 53)
for f in sorted(CACHE.glob("*.parquet")):
    sym = f.stem
    try:
        d = pd.read_parquet(f)
        print(f"{sym:<20} {len(d):>6} "
              f"{str(d.index[0].date()):>12} "
              f"{str(d.index[-1].date()):>12}")
    except Exception:
        pass