"""
TTM Squeeze Strategie
======================
Basiert auf John Carter's "Mastering the Trade" Kapitel 11.

Konzept:
1. Bollinger Bands (BB) innerhalb Keltner Channels (KC) = Squeeze ON
   → Markt sammelt Energie, großer Move kommt
2. Momentum Histogramm (Linear Regression) zeigt Richtung
3. Entry wenn Squeeze sich löst (BB > KC) + Momentum positiv/negativ
4. Exit wenn Momentum dreht

Warum es funktioniert:
- Märkte wechseln zwischen Trend und Konsolidierung
- Squeeze erkennt Konsolidierung BEVOR der Ausbruch passiert
- Momentum zeigt Richtung des Ausbruchs
"""

import pandas as pd
import numpy as np
from strategies.breakout_retest import BaseStrategy


def compute_ttm_squeeze(
    df: pd.DataFrame,
    bb_period: int = 20,
    bb_mult:   float = 2.0,
    kc_period: int = 20,
    kc_mult:   float = 1.5,
    mom_period: int = 12,
) -> pd.DataFrame:
    """
    Berechnet TTM Squeeze Indikatoren.

    Returns DataFrame mit:
        squeeze_on:  True wenn BB innerhalb KC (Energie sammelt sich)
        squeeze_off: True wenn BB außerhalb KC (Ausbruch beginnt)
        momentum:    Linear Regression Momentum
        mom_rising:  True wenn Momentum steigt
        mom_falling: True wenn Momentum fällt
    """
    df = df.copy()
    close = df["Close"]
    high  = df["High"]
    low   = df["Low"]

    # Bollinger Bands
    bb_mid   = close.rolling(bb_period).mean()
    bb_std   = close.rolling(bb_period).std()
    bb_upper = bb_mid + bb_mult * bb_std
    bb_lower = bb_mid - bb_mult * bb_std
    bb_width = bb_upper - bb_lower

    # Keltner Channels (ATR-basiert)
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr      = tr.rolling(kc_period).mean()
    kc_mid   = close.ewm(span=kc_period).mean()
    kc_upper = kc_mid + kc_mult * atr
    kc_lower = kc_mid - kc_mult * atr
    kc_width = kc_upper - kc_lower

    # Squeeze Bedingung
    df["squeeze_on"]  = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    df["squeeze_off"] = (bb_upper >= kc_upper) | (bb_lower <= kc_lower)
    df["bb_width"]    = bb_width
    df["kc_width"]    = kc_width

    # Momentum via Linear Regression (Carter's Methode)
    # Misst wie weit Preis vom Mittelpunkt von High/Low/Close entfernt ist
    highest_high = high.rolling(mom_period).max()
    lowest_low   = low.rolling(mom_period).min()
    mid_hl       = (highest_high + lowest_low) / 2
    mid_bb       = (bb_upper + bb_lower) / 2
    delta        = close - (mid_hl + mid_bb) / 2

    def linreg(series, n):
        x      = np.arange(n)
        x_mean = x.mean()
        x_var  = ((x - x_mean) ** 2).sum()
        def _lr(y):
            if np.isnan(y).any():
                return np.nan
            slope = ((x - x_mean) * (y - y.mean())).sum() / x_var
            return slope * (n-1) + (y.mean() - slope * x_mean)
        return series.rolling(n).apply(_lr, raw=True)

    df["momentum"]    = linreg(delta, mom_period)
    df["mom_prev"]  = df["momentum"].shift(1)
    df["mom_rising"]  = df["momentum"] > df["mom_prev"]
    df["mom_falling"] = df["momentum"] < df["mom_prev"]

    # Momentum Farbe wie in TradeStation
    df["mom_green"]      = (df["momentum"] > 0) & df["mom_rising"]   # Stark Long
    df["mom_lightgreen"] = (df["momentum"] > 0) & df["mom_falling"]  # Long schwaecher
    df["mom_red"]        = (df["momentum"] < 0) & df["mom_falling"]  # Stark Short
    df["mom_lightred"]   = (df["momentum"] < 0) & df["mom_rising"]   # Short schwaecher

    return df


class TTMSqueezeStrategy(BaseStrategy):
    """
    TTM Squeeze Trend-Following Strategie.

    Entry Regeln (Long):
    1. Squeeze war ON (mindestens N Bars)
    2. Squeeze geht OFF (Ausbruch beginnt)
    3. Momentum ist positiv UND steigt (gruen)
    4. SMA200 Trend-Filter (optional)

    Exit Regeln:
    - Momentum dreht negativ (hellrot oder rot)
    - ODER Preis unter SMA50

    Diese Strategie funktioniert am besten auf:
    - XAUUSD 15min/1H (Gold — klare Trends)
    - NQ/ES 5min (Futures — liquid)
    - EURUSD 15min (Forex — klare Ausbrueche)
    """

    def __init__(
        self,
        min_squeeze_bars: int   = 3,     # Minimum Bars im Squeeze
        use_sma_filter:   bool  = True,  # SMA200 Trend-Filter
        use_anchor:       bool  = False, # Anchor Chart Filter (HTF)
        cooldown:         int   = 5,
    ):
        self.min_squeeze_bars = min_squeeze_bars
        self.use_sma_filter   = use_sma_filter
        self.use_anchor       = use_anchor
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0
        self._squeeze_count   = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["squeeze_on", "squeeze_off", "momentum",
                  "mom_rising", "mom_falling", "mom_green",
                  "mom_red", "mom_lightred"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row  = df.iloc[i]
        prev = df.iloc[i-1]

        squeeze_on  = bool(row["squeeze_on"])
        squeeze_off = bool(row["squeeze_off"])
        mom         = float(row["momentum"])
        mom_rising  = bool(row["mom_rising"])
        mom_falling = bool(row["mom_falling"])
        mom_prev    = float(prev["momentum"])

        # Squeeze Counter
        if squeeze_on:
            self._squeeze_count += 1
        else:
            if squeeze_off and self._squeeze_count > 0:
                pass  # Squeeze hat sich gerade geloest
            self._squeeze_count = 0

        # SMA200 Filter
        trend_up   = True
        trend_down = True
        if self.use_sma_filter and "sma200" in df.columns:
            close  = float(row["Close"])
            sma200 = float(row["sma200"])
            if not pd.isna(sma200):
                trend_up   = close > sma200
                trend_down = close < sma200

        # Squeeze loest sich gerade
        squeeze_release = (bool(prev["squeeze_on"]) and squeeze_off)

        # === ENTRY ===
        if self._position == 0:

            # Long: Squeeze loest sich + Momentum positiv + steigt
            if (self._squeeze_count >= self.min_squeeze_bars or squeeze_release):
                if mom > 0 and mom_rising and trend_up:
                    self._position    = 1
                    self._last_bar    = i
                    self._squeeze_count = 0
                    return "buy"

                # Short: Squeeze loest sich + Momentum negativ + faellt
                if mom < 0 and mom_falling and trend_down:
                    self._position    = -1
                    self._last_bar    = i
                    self._squeeze_count = 0
                    return "sell"

        # === EXIT ===
        # Long Exit: Momentum dreht negativ
        if self._position == 1:
            if mom < 0 or (mom > 0 and mom_falling and mom < mom_prev * 0.5):
                self._position = 0
                return "flat"
            # SMA50 Stop
            if "sma50" in df.columns:
                sma50 = float(row.get("sma50", 0))
                if not pd.isna(sma50) and float(row["Close"]) < sma50:
                    self._position = 0
                    return "flat"

        # Short Exit: Momentum dreht positiv
        if self._position == -1:
            if mom > 0 or (mom < 0 and mom_rising and mom > mom_prev * 0.5):
                self._position = 0
                return "flat"
            if "sma50" in df.columns:
                sma50 = float(row.get("sma50", 0))
                if not pd.isna(sma50) and float(row["Close"]) > sma50:
                    self._position = 0
                    return "flat"

        return "flat"