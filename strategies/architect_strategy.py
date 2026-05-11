"""
Architect-inspirierte Strategien fuer den FTMO Bot
=====================================================
Portierung der bewährten Architect EA Logik nach Python.

Kern-Strategien:
1. Gold ADX H1   — RMI + Spearman Rank + ADX Trend (XAUUSD)
2. Vigorous M1   — RMI + RMI Ranger + MAMA/FAMA (EURUSD)
3. Sharpshooter  — MACD Div + Aroon + BB Div (EURUSD/GBPUSD)
"""

import pandas as pd
import numpy as np
from strategies.breakout_retest import BaseStrategy


# ---------------------------------------------------------------------------
# Indikatoren
# ---------------------------------------------------------------------------

def compute_rmi(close: pd.Series, period=14, momentum=3) -> pd.Series:
    """Relative Momentum Index — wie RSI aber mit N-Bar Momentum."""
    delta    = close - close.shift(momentum)
    gain     = delta.clip(lower=0)
    loss     = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1/period, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1/period, min_periods=period).mean()
    rs       = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def compute_rmi_ranger(close: pd.Series, period=21,
                       momentum=4, smooth=3) -> pd.Series:
    """RMI Ranger — geglaetteter RMI fuer Trend-Erkennung."""
    rmi = compute_rmi(close, period, momentum)
    return rmi.ewm(span=smooth).mean()


def compute_spearman(close: pd.Series, period=14) -> pd.Series:
    """Spearman Rank Korrelation — Trend-Stärke unabhaengig von Skalierung."""
    def _spearman(x):
        n = len(x)
        if n < 3:
            return 0.0
        ranks  = pd.Series(x).rank().values
        t_rank = np.arange(1, n+1)
        d_sq   = ((ranks - t_rank) ** 2).sum()
        return 1.0 - 6 * d_sq / (n * (n**2 - 1))
    return close.rolling(period).apply(_spearman, raw=True)


def compute_adx(df: pd.DataFrame, period=14) -> pd.Series:
    """ADX — Trend-Stärke (>25 = starker Trend)."""
    high  = df["High"]; low = df["Low"]; close = df["Close"]
    tr    = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    dm_p = ((high - high.shift()) > (low.shift() - low)).astype(float)
    dm_m = ((low.shift() - low) > (high - high.shift())).astype(float)
    dm_p *= (high - high.shift()).clip(lower=0)
    dm_m *= (low.shift() - low).clip(lower=0)
    atr   = tr.ewm(alpha=1/period, min_periods=period).mean()
    di_p  = 100 * dm_p.ewm(alpha=1/period).mean() / atr
    di_m  = 100 * dm_m.ewm(alpha=1/period).mean() / atr
    dx    = (100 * (di_p - di_m).abs() /
             (di_p + di_m).replace(0, np.nan))
    return dx.ewm(alpha=1/period, min_periods=period).mean()


def compute_mama_fama(close: pd.Series,
                      fast=0.5, slow=0.05) -> tuple[pd.Series, pd.Series]:
    """
    MESA Adaptive Moving Average (MAMA) und Following Adaptive MA (FAMA).
    Adaptiver Trend-Filter — wechselt zwischen Trend und Range.
    """
    n    = len(close)
    mama = close.copy()
    fama = close.copy()
    phase_prev = 0.0
    mama_prev  = float(close.iloc[0])
    fama_prev  = float(close.iloc[0])

    for i in range(1, n):
        p = float(close.iloc[i])
        phase = np.angle(np.fft.fft([float(close.iloc[max(0,i-3):i+1].mean())]))[0] if i > 3 else 0
        delta_phase = max(phase - phase_prev, 1)
        alpha = fast / delta_phase
        alpha = max(slow, min(fast, alpha))
        mama_val = alpha * p + (1 - alpha) * mama_prev
        fama_val = 0.5 * alpha * mama_val + (1 - 0.5 * alpha) * fama_prev
        mama.iloc[i] = mama_val
        fama.iloc[i] = fama_val
        mama_prev = mama_val
        fama_prev = fama_val
        phase_prev = phase

    return mama, fama


def compute_consecutive_candles(df: pd.DataFrame, n=3) -> pd.Series:
    """
    Consecutive Candles Signal.
    +1 wenn N aufeinanderfolgende bullische Kerzen
    -1 wenn N aufeinanderfolgende baerische Kerzen
    """
    bullish = (df["Close"] > df["Open"]).astype(int)
    bearish = (df["Close"] < df["Open"]).astype(int)
    bull_streak = bullish.rolling(n).sum() == n
    bear_streak = bearish.rolling(n).sum() == n
    signal = pd.Series(0, index=df.index)
    signal[bull_streak] =  1
    signal[bear_streak] = -1
    return signal


def compute_macd_divergence(close: pd.Series,
                             fast=12, slow=26, sig=9) -> pd.Series:
    """MACD Divergence — vektorisiert."""
    ema_f  = close.ewm(span=fast).mean()
    ema_s  = close.ewm(span=slow).mean()
    hist   = (ema_f - ema_s) - (ema_f - ema_s).ewm(span=sig).mean()

    # Bullish: hist macht Higher Low waehrend Preis Lower Low
    hist_min5  = hist.rolling(5).min().shift(1)
    price_min5 = close.rolling(5).min().shift(1)

    bull = (close <= price_min5) & (hist > hist_min5)
    bear = (close >= close.rolling(5).max().shift(1)) & \
           (hist < hist.rolling(5).max().shift(1))

    result = pd.Series(0, index=close.index)
    result[bull] =  1
    result[bear] = -1
    return result


def add_architect_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Fuegt alle Architect-Indikatoren hinzu."""
    df = df.copy()
    df["rmi14"]        = compute_rmi(df["Close"], 14, 3)
    df["rmi_ranger"]   = compute_rmi_ranger(df["Close"], 21, 4, 3)
    df["spearman14"]   = compute_spearman(df["Close"], 14)
    df["adx14"]        = compute_adx(df, 14)
    df["cc3"]          = compute_consecutive_candles(df, 3)
    df["macd_div"]     = compute_macd_divergence(df["Close"])
    mama, fama         = compute_mama_fama(df["Close"])
    df["mama"]         = mama
    df["fama"]         = fama
    df["mama_bull"]    = (mama > fama).astype(int)
    return df


# ---------------------------------------------------------------------------
# Strategie 1: Gold ADX H1
# ---------------------------------------------------------------------------

class GoldADXStrategy(BaseStrategy):
    """
    XAUUSD H1 — portiert von Architect Gold_ADX_Trend.
    Signal:  RMI Cross + Spearman Rank Confirmation
    Filter:  ADX > 25 (nur bei Trend handeln)
             SMA200 Trend-Richtung
    """
    def __init__(self, rmi_long=35, rmi_short=65,
                 spearman_min=0.3, adx_min=25, cooldown=3):
        self.rmi_long      = rmi_long
        self.rmi_short     = rmi_short
        self.spearman_min  = spearman_min
        self.adx_min       = adx_min
        self.cooldown      = cooldown
        self._last_bar     = -999
        self._position     = 0

    def generate_signal(self, df, i):
        if i < 30 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rmi14","rmi_ranger","spearman14","adx14","sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row  = df.iloc[i]; prev = df.iloc[i-1]
        close    = float(row["Close"])
        rmi      = float(row["rmi14"])
        rmi_p    = float(prev["rmi14"])
        ranger   = float(row["rmi_ranger"])
        spearman = float(row["spearman14"])
        adx      = float(row["adx14"])
        sma200   = float(row["sma200"])

        # ADX Filter
        if adx < self.adx_min:
            return "flat"

        trend_up   = close > sma200 and spearman > self.spearman_min
        trend_down = close < sma200 and spearman < -self.spearman_min

        # RMI Cross aus ueberverkauft/ueberkauft
        rmi_bull = rmi_p < self.rmi_long  and rmi >= self.rmi_long  and ranger < 50
        rmi_bear = rmi_p > self.rmi_short and rmi <= self.rmi_short and ranger > 50

        if trend_up and rmi_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and rmi_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit
        if self._position == 1 and (rmi > 70 or close < sma200):
            self._position = 0; return "flat"
        if self._position == -1 and (rmi < 30 or close > sma200):
            self._position = 0; return "flat"
        return "flat"


# ---------------------------------------------------------------------------
# Strategie 2: Vigorous EURUSD M1/M15
# ---------------------------------------------------------------------------

class VigorousStrategy(BaseStrategy):
    """
    EURUSD M1/M15 — portiert von Architect Vigorous.
    Signal:  RMI + RMI Ranger
    Filter:  MAMA/FAMA Trend + ADX H4 (simuliert via SMA200)
    """
    def __init__(self, rmi_period=14, ranger_period=21,
                 adx_min=20, cooldown=5):
        self.rmi_period    = rmi_period
        self.ranger_period = ranger_period
        self.adx_min       = adx_min
        self.cooldown      = cooldown
        self._last_bar     = -999
        self._position     = 0

    def generate_signal(self, df, i):
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rmi14","rmi_ranger","mama","fama","adx14","sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row  = df.iloc[i]; prev = df.iloc[i-1]
        close   = float(row["Close"])
        rmi     = float(row["rmi14"])
        rmi_p   = float(prev["rmi14"])
        ranger  = float(row["rmi_ranger"])
        ranger_p = float(prev["rmi_ranger"])
        mama    = float(row["mama"])
        fama    = float(row["fama"])
        adx     = float(row["adx14"])
        sma200  = float(row["sma200"])

        # MAMA/FAMA Trend Filter
        mama_bull = mama > fama
        mama_bear = mama < fama

        # ADX Filter
        if adx < self.adx_min:
            return "flat"

        # RMI Ranger Cross
        ranger_bull = ranger_p < 50 and ranger >= 50
        ranger_bear = ranger_p > 50 and ranger <= 50

        # RMI Confirmation
        rmi_ok_long  = rmi < 60
        rmi_ok_short = rmi > 40

        if mama_bull and ranger_bull and rmi_ok_long and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if mama_bear and ranger_bear and rmi_ok_short and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit
        if self._position == 1 and (mama < fama or rmi > 75):
            self._position = 0; return "flat"
        if self._position == -1 and (mama > fama or rmi < 25):
            self._position = 0; return "flat"
        return "flat"


# ---------------------------------------------------------------------------
# Strategie 3: Sharpshooter EURUSD/GBPUSD M15
# ---------------------------------------------------------------------------

class SharpshooterStrategy(BaseStrategy):
    """
    EURUSD/GBPUSD M15 — portiert von Architect Sharpshooter.
    Signal:  MACD Divergence + Aroon + BB Divergence
    Confluence: mindestens 2 von 3 Signalen
    """
    def __init__(self, aroon_period=14, bb_period=20,
                 bb_std=2.0, cooldown=5):
        self.aroon_period = aroon_period
        self.bb_period    = bb_period
        self.bb_std       = bb_std
        self.cooldown     = cooldown
        self._last_bar    = -999
        self._position    = 0

    def generate_signal(self, df, i):
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["macd_div","sma200","bb_upper","bb_lower","rsi14"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        macd_div = float(row["macd_div"])
        sma200   = float(row["sma200"])
        bb_up    = float(row["bb_upper"])
        bb_lo    = float(row["bb_lower"])
        rsi      = float(row["rsi14"])

        # Aroon (vereinfacht via RSI)
        aroon_bull = rsi < 40
        aroon_bear = rsi > 60

        # BB Divergence (Preis außerhalb der Bänder)
        bb_bull = close < bb_lo
        bb_bear = close > bb_up

        # MACD Divergence
        macd_bull = macd_div > 0
        macd_bear = macd_div < 0

        # Confluence: 2 von 3
        long_score  = sum([macd_bull, aroon_bull, bb_bull])
        short_score = sum([macd_bear, aroon_bear, bb_bear])

        trend_up   = close > sma200
        trend_down = close < sma200

        if trend_up and long_score >= 2 and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and short_score >= 2 and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit: RSI normalisiert
        if self._position == 1 and rsi > 65:
            self._position = 0; return "flat"
        if self._position == -1 and rsi < 35:
            self._position = 0; return "flat"
        return "flat"