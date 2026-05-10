"""
Mean-Reversion Strategy Suite
==============================
Edge 1: Z-Score Reversion  — Preis > 2σ vom Rolling Mean
Edge 2: RSI(2) Extremes    — RSI unter 10 / über 90 + SMA200 Filter
Edge 3: Bollinger Squeeze  — Close außerhalb Band, nur bei engem BBW
Edge 4: Cross-Asset Spread — NAS100 vs SP500, Gold vs DXY

Regime-Filter: ADX(14) < 25 = Range → MR aktiv | ADX > 30 = Trend → deaktiviert
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from strategies.breakout_retest import BaseStrategy


def compute_zscore(series: pd.Series, window: int = 20) -> pd.Series:
    mean = series.rolling(window).mean()
    std  = series.rolling(window).std()
    return (series - mean) / std.replace(0, np.nan)

def compute_rsi(close: pd.Series, period: int = 2) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))

def compute_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h, l, c = df["High"], df["Low"], df["Close"]
    tr   = pd.concat([h-l, (h-c.shift()).abs(), (l-c.shift()).abs()], axis=1).max(axis=1)
    dm_p = (h - h.shift()).clip(lower=0)
    dm_m = (l.shift() - l).clip(lower=0)
    dm_p = dm_p.where(dm_p > dm_m, 0)
    dm_m = dm_m.where(dm_m > dm_p.where(dm_p > dm_m, 0), 0)
    atr  = tr.ewm(span=period, adjust=False).mean()
    di_p = 100 * dm_p.ewm(span=period, adjust=False).mean() / atr
    di_m = 100 * dm_m.ewm(span=period, adjust=False).mean() / atr
    dx   = 100 * (di_p - di_m).abs() / (di_p + di_m).replace(0, np.nan)
    return dx.ewm(span=period, adjust=False).mean()

def add_mr_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["zscore_20"] = compute_zscore(c, 20)
    df["zscore_60"] = compute_zscore(c, 60)
    df["rsi2"]      = compute_rsi(c, 2)
    df["rsi14"]     = compute_rsi(c, 14)
    df["sma200"]    = c.rolling(200).mean()
    mid             = c.rolling(20).mean()
    std             = c.rolling(20).std()
    df["bb_mid"]    = mid
    df["bb_upper"]  = mid + 2 * std
    df["bb_lower"]  = mid - 2 * std
    df["bbw"]       = (df["bb_upper"] - df["bb_lower"]) / mid.replace(0, np.nan)
    df["bb_pct"]    = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    df["adx"]       = compute_adx(df, 14)
    return df


class ZScoreReversionStrategy(BaseStrategy):
    """Long wenn Z-Score < -entry_z. Short wenn Z-Score > +entry_z. Exit bei exit_z."""
    def __init__(self, window=20, entry_z=2.0, exit_z=0.5, adx_max=25.0, cooldown=3):
        self.window=window; self.entry_z=entry_z; self.exit_z=exit_z
        self.adx_max=adx_max; self.cooldown=cooldown
        self._last_bar=-999; self._position=0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < self.window+10 or i-self._last_bar < self.cooldown: return "flat"
        row = df.iloc[i]
        if "zscore_20" not in df.columns or pd.isna(row.get("zscore_20")): return "flat"
        z   = float(row["zscore_20"])
        adx = float(row.get("adx", 0))
        if adx > self.adx_max: return "flat"
        if z < -self.entry_z and self._position != 1:
            self._position=1; self._last_bar=i; return "buy"
        if z > self.entry_z and self._position != -1:
            self._position=-1; self._last_bar=i; return "sell"
        if self._position == 1 and z > -self.exit_z:
            self._position=0; return "flat"
        if self._position == -1 and z < self.exit_z:
            self._position=0; return "flat"
        return "flat"


class RSI2Strategy(BaseStrategy):
    """RSI(2) < rsi_long + Close > SMA200 → Long. RSI(2) > rsi_short + Close < SMA200 → Short."""
    def __init__(self, rsi_long=10.0, rsi_short=90.0, rsi_exit=50.0, adx_max=35.0, cooldown=2):
        self.rsi_long=rsi_long; self.rsi_short=rsi_short; self.rsi_exit=rsi_exit
        self.adx_max=adx_max; self.cooldown=cooldown
        self._last_bar=-999; self._position=0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i-self._last_bar < self.cooldown: return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        if "rsi2" not in df.columns or pd.isna(row.get("rsi2")): return "flat"
        rsi2   = float(row["rsi2"])
        adx    = float(row.get("adx", 0))
        sma200 = float(row.get("sma200", close))
        if adx > self.adx_max: return "flat"
        if rsi2 < self.rsi_long and close > sma200 and self._position != 1:
            self._position=1; self._last_bar=i; return "buy"
        if rsi2 > self.rsi_short and close < sma200 and self._position != -1:
            self._position=-1; self._last_bar=i; return "sell"
        if self._position == 1 and rsi2 > self.rsi_exit:
            self._position=0; return "flat"
        if self._position == -1 and rsi2 < self.rsi_exit:
            self._position=0; return "flat"
        return "flat"


class BollingerReversionStrategy(BaseStrategy):
    """Close < BB Lower → Long. Close > BB Upper → Short. Nur bei engem BBW (Squeeze)."""
    def __init__(self, bbw_max=0.08, adx_max=25.0, cooldown=3):
        self.bbw_max=bbw_max; self.adx_max=adx_max; self.cooldown=cooldown
        self._last_bar=-999; self._position=0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 30 or i-self._last_bar < self.cooldown: return "flat"
        row = df.iloc[i]
        for col in ["bb_upper","bb_lower","bb_mid","bbw"]:
            if col not in df.columns or pd.isna(row.get(col)): return "flat"
        close=float(row["Close"]); upper=float(row["bb_upper"])
        lower=float(row["bb_lower"]); mid=float(row["bb_mid"])
        bbw=float(row["bbw"]); adx=float(row.get("adx",0))
        if bbw > self.bbw_max or adx > self.adx_max: return "flat"
        if close < lower and self._position != 1:
            self._position=1; self._last_bar=i; return "buy"
        if close > upper and self._position != -1:
            self._position=-1; self._last_bar=i; return "sell"
        if self._position == 1 and close > mid:
            self._position=0; return "flat"
        if self._position == -1 and close < mid:
            self._position=0; return "flat"
        return "flat"


class SpreadReversionStrategy(BaseStrategy):
    """Spread-Z-Score zwischen zwei Assets. Benötigt 'spread_zscore' Spalte (via compute_spread)."""
    def __init__(self, entry_z=2.0, exit_z=0.5, adx_max=28.0, cooldown=5):
        self.entry_z=entry_z; self.exit_z=exit_z; self.adx_max=adx_max; self.cooldown=cooldown
        self._last_bar=-999; self._position=0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 70 or i-self._last_bar < self.cooldown: return "flat"
        if "spread_zscore" not in df.columns: return "flat"
        row = df.iloc[i]
        if pd.isna(row.get("spread_zscore")): return "flat"
        z=float(row["spread_zscore"]); adx=float(row.get("adx",0))
        if adx > self.adx_max: return "flat"
        if z < -self.entry_z and self._position != 1:
            self._position=1; self._last_bar=i; return "buy"
        if z > self.entry_z and self._position != -1:
            self._position=-1; self._last_bar=i; return "sell"
        if self._position == 1 and z > -self.exit_z:
            self._position=0; return "flat"
        if self._position == -1 and z < self.exit_z:
            self._position=0; return "flat"
        return "flat"

    @staticmethod
    def compute_spread(df_primary: pd.DataFrame, df_secondary: pd.DataFrame, window: int = 60) -> pd.DataFrame:
        df    = df_primary.copy()
        log_p = np.log(df_primary["Close"])
        log_s = np.log(df_secondary["Close"].reindex(df_primary.index, method="ffill"))
        beta  = log_p.rolling(window).cov(log_s) / log_s.rolling(window).var().replace(0, np.nan)
        spread = log_p - beta * log_s
        df["spread"]        = spread
        df["spread_zscore"] = compute_zscore(spread, window)
        df["spread_beta"]   = beta
        return df


class MeanReversionConfluence(BaseStrategy):
    """
    Kombiniert alle vier Edges. Trade nur wenn ≥ min_score Edges übereinstimmen.
    Score Long: +1 je Edge (Z-Score, RSI2, Bollinger, Spread) + Bonus bei ADX < 15.
    """
    def __init__(self, min_score=3, zscore_threshold=1.5, rsi2_long=20.0,
                 rsi2_short=80.0, bbw_max=0.09, adx_max=25.0, cooldown=4):
        self.min_score=min_score; self.zscore_threshold=zscore_threshold
        self.rsi2_long=rsi2_long; self.rsi2_short=rsi2_short
        self.bbw_max=bbw_max; self.adx_max=adx_max; self.cooldown=cooldown
        self._last_bar=-999; self._position=0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i-self._last_bar < self.cooldown: return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        adx   = float(row.get("adx", 0))
        if adx > self.adx_max: return "flat"

        score = 0
        if "zscore_20" in df.columns and not pd.isna(row.get("zscore_20")):
            z = float(row["zscore_20"])
            if z < -self.zscore_threshold: score += 1
            elif z > self.zscore_threshold: score -= 1
        if "rsi2" in df.columns and not pd.isna(row.get("rsi2")):
            rsi2=float(row["rsi2"]); sma200=float(row.get("sma200", close))
            if rsi2 < self.rsi2_long and close > sma200: score += 1
            elif rsi2 > self.rsi2_short and close < sma200: score -= 1
        if all(c in df.columns for c in ["bb_upper","bb_lower","bbw"]):
            bbw=float(row.get("bbw",1.0))
            if bbw < self.bbw_max:
                if close < float(row["bb_lower"]): score += 1
                elif close > float(row["bb_upper"]): score -= 1
        if "spread_zscore" in df.columns and not pd.isna(row.get("spread_zscore")):
            sz=float(row["spread_zscore"])
            if sz < -self.zscore_threshold: score += 1
            elif sz > self.zscore_threshold: score -= 1
        if adx < 15:
            score = score + (1 if score > 0 else -1 if score < 0 else 0)

        if score >= self.min_score and self._position != 1:
            self._position=1; self._last_bar=i; return "buy"
        if score <= -self.min_score and self._position != -1:
            self._position=-1; self._last_bar=i; return "sell"
        if self._position == 1 and score <= 0:
            self._position=0; return "flat"
        if self._position == -1 and score >= 0:
            self._position=0; return "flat"
        return "flat"

    def score_breakdown(self, df: pd.DataFrame, i: int) -> dict:
        row = df.iloc[i]
        return {
            "zscore_20":    round(float(row.get("zscore_20", 0)), 3),
            "rsi2":         round(float(row.get("rsi2", 50)), 1),
            "bbw":          round(float(row.get("bbw", 0)), 4),
            "adx":          round(float(row.get("adx", 0)), 1),
            "spread_zscore": round(float(row["spread_zscore"]), 3)
                             if "spread_zscore" in df.columns and not pd.isna(row.get("spread_zscore")) else None,
        }
