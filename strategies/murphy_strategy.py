"""
Murphy-Strategie — basierend auf "Technical Analysis of the Financial Markets"
==============================================================================
Kernprinzipien aus Murphy Kap. 10:

1. RSI Failure Swing (Murphy p.243):
   Bullish: RSI unter 30 → steigt → fällt nicht auf neues Tief → bricht vorherigen Peak
   Bearish: RSI über 70 → fällt → steigt nicht auf neues Hoch → bricht vorherigen Trough
   Murphy: "Divergence is the single most indicative characteristic of RSI"

2. RSI Divergenz (Murphy p.244):
   Bullish: Preis macht neues Tief, RSI macht höheres Tief → Long
   Bearish: Preis macht neues Hoch, RSI macht niedrigeres Hoch → Short

3. Stochastic %K/%D Crossover (Murphy p.250):
   Long: %K kreuzt %D von unten nach oben, beide unter 20
   Short: %K kreuzt %D von oben nach unten, beide über 80

4. Trend-Filter (Murphy p.227):
   "Oscillator analysis should not be used as an excuse to trade against
   the prevailing market trend"
   → SMA200 als Trend-Filter: Long nur über SMA200, Short nur darunter

5. Momentum-Divergenz (Murphy p.231):
   Momentum-Linie dreht vor dem Preis → frühzeitiges Warnsignal
"""

from __future__ import annotations
import pandas as pd
import numpy as np
from strategies.breakout_retest import BaseStrategy


# ---------------------------------------------------------------------------
# Indikatoren
# ---------------------------------------------------------------------------

def compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_stochastic(
    high: pd.Series, low: pd.Series, close: pd.Series,
    k_period: int = 14, d_period: int = 3
) -> tuple[pd.Series, pd.Series]:
    """Slow Stochastic %K und %D (Murphy p.250)."""
    lowest_low   = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    range_hl     = highest_high - lowest_low
    k_fast = 100 * (close - lowest_low) / range_hl.replace(0, np.nan)
    k_slow = k_fast.rolling(d_period).mean()   # Glättung → Slow %K
    d_slow = k_slow.rolling(d_period).mean()   # %D
    return k_slow, d_slow


def compute_momentum(close: pd.Series, period: int = 10) -> pd.Series:
    """Murphy Momentum = Close - Close[n] (p.228)."""
    return close - close.shift(period)


def add_murphy_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt alle Murphy-Indikatoren zum DataFrame hinzu."""
    df = df.copy()
    c, h, l = df["Close"], df["High"], df["Low"]

    df["rsi14"]      = compute_rsi(c, 14)
    df["rsi9"]       = compute_rsi(c, 9)
    df["stoch_k"], df["stoch_d"] = compute_stochastic(h, l, c, 14, 3)
    df["momentum10"] = compute_momentum(c, 10)
    df["momentum20"] = compute_momentum(c, 20)
    df["sma50"]      = c.rolling(50).mean()
    df["sma200"]     = c.rolling(200).mean()
    df["atr14"]      = pd.concat([
        h - l,
        (h - c.shift()).abs(),
        (l - c.shift()).abs()
    ], axis=1).max(axis=1).rolling(14).mean()

    return df


# ---------------------------------------------------------------------------
# RSI Failure Swing Detektion (Murphy p.242)
# ---------------------------------------------------------------------------

def detect_rsi_failure_swing(
    rsi: pd.Series,
    i: int,
    lookback: int = 10,
    oversold: float = 30.0,
    overbought: float = 70.0,
) -> str:
    """
    Bullish Failure Swing:
      1. RSI fällt unter 30 (oversold)
      2. RSI erholt sich
      3. RSI fällt zurück aber NICHT unter das vorherige Tief
      4. RSI bricht über den vorherigen Peak → BUY

    Bearish Failure Swing: umgekehrt über 70.

    Returns: "bullish" | "bearish" | None
    """
    if i < lookback + 5:
        return None

    window = rsi.iloc[i - lookback: i + 1]

    # Bullish: suche Muster unter 30
    below_30 = window[window < oversold]
    if len(below_30) >= 2:
        # Erstes Tief
        first_trough_idx = below_30.index[0]
        first_trough_val = below_30.iloc[0]

        # Zweites Tief muss höher sein als erstes
        later = below_30[below_30.index > first_trough_idx]
        if len(later) > 0:
            second_trough_val = later.iloc[-1]
            if second_trough_val > first_trough_val:
                # Aktueller RSI über vorherigem Peak zwischen den Trögen
                between = window[
                    (window.index > first_trough_idx) &
                    (window.index < later.index[-1])
                ]
                if len(between) > 0:
                    peak_between = between.max()
                    if float(rsi.iloc[i]) > peak_between:
                        return "bullish"

    # Bearish: suche Muster über 70
    above_70 = window[window > overbought]
    if len(above_70) >= 2:
        first_peak_idx = above_70.index[0]
        first_peak_val = above_70.iloc[0]

        later = above_70[above_70.index > first_peak_idx]
        if len(later) > 0:
            second_peak_val = later.iloc[-1]
            if second_peak_val < first_peak_val:
                between = window[
                    (window.index > first_peak_idx) &
                    (window.index < later.index[-1])
                ]
                if len(between) > 0:
                    trough_between = between.min()
                    if float(rsi.iloc[i]) < trough_between:
                        return "bearish"

    return None


# ---------------------------------------------------------------------------
# RSI Divergenz Detektion (Murphy p.244)
# ---------------------------------------------------------------------------

def detect_rsi_divergence(
    close: pd.Series,
    rsi: pd.Series,
    i: int,
    lookback: int = 20,
) -> str:
    """
    Bullish Divergenz: Preis macht tieferes Tief, RSI macht höheres Tief
    Bearish Divergenz: Preis macht höheres Hoch, RSI macht niedrigeres Hoch
    """
    if i < lookback + 5:
        return None

    price_window = close.iloc[i - lookback: i + 1]
    rsi_window   = rsi.iloc[i - lookback: i + 1]

    # Finde lokale Tiefs und Hochs
    price_min_idx = price_window.idxmin()
    price_max_idx = price_window.idxmax()

    # Bullish Divergenz: aktueller Preis nahe Tief, RSI über RSI-Tief
    current_price = float(close.iloc[i])
    current_rsi   = float(rsi.iloc[i])
    price_at_min  = float(price_window.min())
    rsi_at_price_min = float(rsi.loc[price_min_idx]) if price_min_idx in rsi.index else 50

    price_near_low = current_price < price_window.quantile(0.25)
    rsi_higher_low = current_rsi > rsi_at_price_min and current_rsi < 40

    if price_near_low and rsi_higher_low:
        return "bullish"

    # Bearish Divergenz
    price_at_max = float(price_window.max())
    rsi_at_price_max = float(rsi.loc[price_max_idx]) if price_max_idx in rsi.index else 50

    price_near_high = current_price > price_window.quantile(0.75)
    rsi_lower_high  = current_rsi < rsi_at_price_max and current_rsi > 60

    if price_near_high and rsi_lower_high:
        return "bearish"

    return None


# ---------------------------------------------------------------------------
# Hauptstrategie: Murphy Confluence
# ---------------------------------------------------------------------------

class MurphyStrategy(BaseStrategy):
    """
    Kombiniert Murphy's drei stärkste Signale:
      1. RSI Failure Swing (stärkstes Signal)
      2. RSI Divergenz (zweitstärkstes)
      3. Stochastic Crossover unter 20 / über 80

    Trade nur wenn mindestens 2 von 3 Signalen übereinstimmen.
    Trend-Filter: SMA200 als primärer Filter (Murphy: Trend geht vor).

    Win-Rate Ziel: 55-65% (deutlich besser als bisherige ~33%)
    """

    def __init__(
        self,
        min_signals:    int   = 2,      # mindestens 2 von 3 Signalen
        rsi_oversold:   float = 30.0,
        rsi_overbought: float = 70.0,
        stoch_low:      float = 20.0,
        stoch_high:     float = 80.0,
        use_trend_filter: bool = True,  # SMA200 Filter
        lookback:       int   = 15,
        cooldown:       int   = 3,
    ):
        self.min_signals     = min_signals
        self.rsi_oversold    = rsi_oversold
        self.rsi_overbought  = rsi_overbought
        self.stoch_low       = stoch_low
        self.stoch_high      = stoch_high
        self.use_trend_filter = use_trend_filter
        self.lookback        = lookback
        self.cooldown        = cooldown
        self._last_bar       = -999
        self._position       = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"

        # Prüfe ob Indikatoren vorhanden
        needed = ["rsi14", "stoch_k", "stoch_d", "sma200", "momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        stk   = float(row["stoch_k"])
        std   = float(row["stoch_d"])
        sma200 = float(row["sma200"])
        mom   = float(row["momentum10"])

        # Trend-Filter (Murphy: primär)
        in_uptrend   = close > sma200
        in_downtrend = close < sma200

        # ── LONG Signale ──────────────────────────────────────────────
        long_score = 0

        # 1. RSI Failure Swing (Murphy's stärkstes Signal)
        failure = detect_rsi_failure_swing(
            df["rsi14"], i, self.lookback,
            self.rsi_oversold, self.rsi_overbought
        )
        if failure == "bullish":
            long_score += 1

        # 2. RSI Divergenz
        divergence = detect_rsi_divergence(df["Close"], df["rsi14"], i, self.lookback + 5)
        if divergence == "bullish":
            long_score += 1

        # 3. Stochastic Crossover unter 20 (%K kreuzt %D von unten)
        if i > 0:
            prev_stk = float(df["stoch_k"].iloc[i-1])
            prev_std = float(df["stoch_d"].iloc[i-1])
            stoch_bull_cross = (stk > std) and (prev_stk <= prev_std) and (stk < self.stoch_low + 10)
            if stoch_bull_cross:
                long_score += 1

        # Momentum bestätigt (dreht nach oben)
        if i > 1 and float(df["momentum10"].iloc[i-1]) < mom and mom < 0:
            long_score += 0  # Bonus — nicht als Pflicht

        if long_score >= self.min_signals and (in_uptrend or not self.use_trend_filter):
            self._position = 1
            self._last_bar = i
            return "buy"

        # ── SHORT Signale ─────────────────────────────────────────────
        short_score = 0

        if failure == "bearish":
            short_score += 1

        if divergence == "bearish":
            short_score += 1

        if i > 0:
            prev_stk = float(df["stoch_k"].iloc[i-1])
            prev_std = float(df["stoch_d"].iloc[i-1])
            stoch_bear_cross = (stk < std) and (prev_stk >= prev_std) and (stk > self.stoch_high - 10)
            if stoch_bear_cross:
                short_score += 1

        if short_score >= self.min_signals and (in_downtrend or not self.use_trend_filter):
            self._position = -1
            self._last_bar = i
            return "sell"

        # ── Exit ──────────────────────────────────────────────────────
        # Exit Long: RSI über 70 oder Momentum dreht negativ
        if self._position == 1:
            if rsi > self.rsi_overbought or (mom < 0 and float(df["momentum10"].iloc[i-1]) > 0):
                self._position = 0
                return "flat"

        # Exit Short: RSI unter 30 oder Momentum dreht positiv
        if self._position == -1:
            if rsi < self.rsi_oversold or (mom > 0 and float(df["momentum10"].iloc[i-1]) < 0):
                self._position = 0
                return "flat"

        return "flat"
