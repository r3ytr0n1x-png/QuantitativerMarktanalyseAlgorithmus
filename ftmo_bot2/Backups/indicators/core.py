"""
Kern-Indikatoren
=================
Alle vektorisiert — keine Python-Schleifen.
Jede Funktion nimmt einen DataFrame und gibt ihn erweitert zurück.
"""

from __future__ import annotations
import pandas as pd
import numpy as np


def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """Average True Range."""
    df = df.copy()
    h, l, c = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs(),
    ], axis=1).max(axis=1)
    df[f"ATR{period}"] = tr.rolling(period).mean()
    return df


def add_sma(df: pd.DataFrame, *periods: int) -> pd.DataFrame:
    """Simple Moving Averages."""
    df = df.copy()
    for p in periods:
        df[f"SMA{p}"] = df["Close"].rolling(p).mean()
    return df


def add_ema(df: pd.DataFrame, *periods: int) -> pd.DataFrame:
    """Exponential Moving Averages."""
    df = df.copy()
    for p in periods:
        df[f"EMA{p}"] = df["Close"].ewm(span=p, adjust=False).mean()
    return df


def add_rsi(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """RSI via Wilder smoothing."""
    df = df.copy()
    delta = df["Close"].diff()
    gain  = delta.clip(lower=0).ewm(alpha=1/period, min_periods=period).mean()
    loss  = (-delta.clip(upper=0)).ewm(alpha=1/period, min_periods=period).mean()
    rs    = gain / loss.replace(0, np.nan)
    df[f"RSI{period}"] = 100 - 100 / (1 + rs)
    return df


def add_bbands(df: pd.DataFrame, period: int = 20, mult: float = 2.0) -> pd.DataFrame:
    """Bollinger Bands."""
    df   = df.copy()
    mid  = df["Close"].rolling(period).mean()
    std  = df["Close"].rolling(period).std()
    df["BB_upper"] = mid + mult * std
    df["BB_lower"] = mid - mult * std
    df["BB_mid"]   = mid
    return df


def add_keltner(df: pd.DataFrame, period: int = 20, mult: float = 1.5) -> pd.DataFrame:
    """Keltner Channels (ATR-basiert)."""
    df   = df.copy()
    h, l, c = df["High"], df["Low"], df["Close"]
    tr  = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    mid = c.ewm(span=period, adjust=False).mean()
    df["KC_upper"] = mid + mult * atr
    df["KC_lower"] = mid - mult * atr
    df["KC_mid"]   = mid
    return df


def add_ttm_squeeze(df: pd.DataFrame,
                    bb_period: int = 20, bb_mult: float = 2.0,
                    kc_period: int = 20, kc_mult: float = 1.5,
                    mom_period: int = 12) -> pd.DataFrame:
    """
    TTM Squeeze:
    - squeeze_on:  BB innerhalb KC → Energie sammelt sich
    - squeeze_off: BB außerhalb KC → Ausbruch möglich
    - momentum:    Linear Regression Momentum (vektorisiert)
    - mom_rising:  Momentum steigt
    """
    df = add_bbands(df, bb_period, bb_mult)
    df = add_keltner(df, kc_period, kc_mult)

    df["squeeze_on"]  = (df["BB_upper"] < df["KC_upper"]) & (df["BB_lower"] > df["KC_lower"])
    df["squeeze_off"] = ~df["squeeze_on"]

    # Momentum: vektorisierte Linear Regression
    h, l, c = df["High"], df["Low"], df["Close"]
    highest = h.rolling(mom_period).max()
    lowest  = l.rolling(mom_period).min()
    delta   = c - ((highest + lowest) / 2 + (df["BB_upper"] + df["BB_lower"]) / 2) / 2

    x     = np.arange(mom_period)
    xm    = x.mean()
    xv    = ((x - xm) ** 2).sum()

    def _lr(y: np.ndarray) -> float:
        if np.isnan(y).any():
            return np.nan
        s = ((x - xm) * (y - y.mean())).sum() / xv
        return s * (mom_period - 1) + (y.mean() - s * xm)

    df["momentum"]   = delta.rolling(mom_period).apply(_lr, raw=True)
    df["mom_rising"] = df["momentum"] > df["momentum"].shift(1)
    return df


def add_htf_ema(df_15m: pd.DataFrame, period: int = 200,
                resample: str = "4h") -> pd.DataFrame:
    """
    HTF EMA auf höherem Timeframe (Standard: 4H).
    Forward-fill auf 15m Index.
    Strenger Macro-Filter.
    """
    df = df_15m.copy()
    close_htf = df["Close"].resample(resample).last().dropna()
    ema_htf   = close_htf.ewm(span=period, adjust=False).mean()
    df[f"HTF_EMA{period}"] = ema_htf.reindex(df.index, method="ffill")
    return df


def add_all(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt alle Standard-Indikatoren hinzu."""
    df = add_atr(df, 14)
    df = add_sma(df, 50, 200)
    df = add_ema(df, 50, 200)
    df = add_rsi(df, 14)
    df = add_ttm_squeeze(df)
    df = add_htf_ema(df, 200, "4h")
    return df
