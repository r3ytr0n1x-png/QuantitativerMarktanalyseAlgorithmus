"""
Data Fetcher
============
Fetches historical OHLCV data for backtesting via yfinance.
Supports Forex, Indices, Commodities and Crypto.

Symbol mapping for FTMO-tradable instruments:
  NAS100  → QQQ  (proxy, or ^NDX)
  DAX     → ^GDAXI (or EWG as proxy)
  Gold    → GC=F  (futures) or GLD (ETF)
  EUR/USD → EURUSD=X
  GBP/USD → GBPUSD=X
  USD/JPY → USDJPY=X
"""

import yfinance as yf
import pandas as pd
from datetime import date, timedelta
from typing import Optional


# Map friendly names to yfinance tickers
SYMBOL_MAP = {
    # Indices
    "NAS100":    "QQQ",
    "NASDAQ":    "^NDX",
    "DAX":       "^GDAXI",
    "SP500":     "^GSPC",
    "DOW":       "^DJI",
    "RUSSELL":   "^RUT",
    # Commodities
    "GOLD":      "GC=F",
    "GLD":       "GLD",
    "OIL":       "CL=F",
    "NATGAS":    "NG=F",
    "SILVER":    "SI=F",
    # Forex
    "EURUSD":    "EURUSD=X",
    "GBPUSD":    "GBPUSD=X",
    "USDJPY":    "USDJPY=X",
    "USDCHF":    "USDCHF=X",
    "AUDUSD":    "AUDUSD=X",
    "USDCAD":    "USDCAD=X",
    # Sector ETFs (for almanac sector plays)
    "XLK":       "XLK",    # Info Tech
    "XLU":       "XLU",    # Utilities
    "XLF":       "XLF",    # Financials
    "XBI":       "XBI",    # Biotech
    "GDX":       "GDX",    # Gold Miners
    "UNG":       "UNG",    # Natural Gas ETF
    "SOXX":      "SOXX",   # Semiconductors
    "KBE":       "KBE",    # Banks
    "XLE":       "XLE",    # Energy
}

VALID_INTERVALS = ["1m","2m","5m","15m","30m","60m","90m","1h","1d","5d","1wk","1mo","3mo"]


def fetch_ohlcv(
    symbol: str,
    start: Optional[str] = None,
    end: Optional[str] = None,
    interval: str = "1d",
    years_back: int = 5,
    auto_adjust: bool = True,
) -> pd.DataFrame:
    """
    Fetch OHLCV data.

    Parameters
    ----------
    symbol      : friendly name (see SYMBOL_MAP) or raw yfinance ticker
    start       : 'YYYY-MM-DD' or None
    end         : 'YYYY-MM-DD' or None (defaults to today)
    interval    : yfinance interval string
    years_back  : if start is None, go back this many years
    auto_adjust : adjust for splits/dividends

    Returns
    -------
    pd.DataFrame with DatetimeIndex and columns: Open, High, Low, Close, Volume
    """
    ticker = SYMBOL_MAP.get(symbol.upper(), symbol)

    if end is None:
        end = date.today().isoformat()
    if start is None:
        start = (date.today() - timedelta(days=365 * years_back)).isoformat()

    df = yf.download(
        ticker,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=auto_adjust,
        progress=False,
        multi_level_index=False,
    )

    if df.empty:
        raise ValueError(f"No data returned for {symbol} ({ticker}). Check ticker or date range.")

    # Standardise column names
    df.columns = [c.capitalize() for c in df.columns]
    df.index.name = "Date"

    # Drop rows with all NaN prices
    df.dropna(subset=["Open", "High", "Low", "Close"], inplace=True)

    return df


def fetch_multi(
    symbols: list[str],
    start: Optional[str] = None,
    end: Optional[str] = None,
    interval: str = "1d",
    years_back: int = 5,
) -> dict[str, pd.DataFrame]:
    """Fetch multiple symbols at once. Returns {symbol: DataFrame}."""
    return {
        sym: fetch_ohlcv(sym, start=start, end=end, interval=interval, years_back=years_back)
        for sym in symbols
    }


def add_basic_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add commonly-used indicators to a OHLCV DataFrame without pandas-ta dependency.
    Includes: SMA20, SMA50, SMA200, EMA12, EMA26, MACD, ATR14, RSI14.
    """
    c = df["Close"].copy()
    h = df["High"].copy()
    l = df["Low"].copy()

    df = df.copy()

    # Moving averages
    df["SMA20"]  = c.rolling(20).mean()
    df["SMA50"]  = c.rolling(50).mean()
    df["SMA200"] = c.rolling(200).mean()

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["EMA12"]       = ema12
    df["EMA26"]       = ema26
    df["MACD"]        = ema12 - ema26
    df["MACD_signal"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_hist"]   = df["MACD"] - df["MACD_signal"]

    # ATR14
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs(),
    ], axis=1).max(axis=1)
    df["ATR14"] = tr.rolling(14).mean()

    # RSI14
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, float("nan"))
    df["RSI14"] = 100 - (100 / (1 + rs))

    # Bollinger Bands (20, 2)
    df["BB_mid"]   = df["SMA20"]
    df["BB_upper"] = df["SMA20"] + 2 * c.rolling(20).std()
    df["BB_lower"] = df["SMA20"] - 2 * c.rolling(20).std()

    return df
