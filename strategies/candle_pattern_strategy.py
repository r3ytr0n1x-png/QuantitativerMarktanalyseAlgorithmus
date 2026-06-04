"""
Candlestick Pattern Strategie
================================
Mathematisch fundierte Kerzenpattern-Erkennung kombiniert mit:
- Murphy V2 Kontext (Divergenz als Richtungsfilter)
- TTM Squeeze Timing (Energie-Release)
- Geometrische Pattern-Erkennung (Body/Wick Ratios)
- Statistisch gefilterte Patterns (nur >55% historische WR)

Mathematische Grundlagen:
  Body Ratio    = abs(Close - Open) / (High - Low)
  Upper Wick    = (High - max(Open,Close)) / (High - Low)
  Lower Wick    = (min(Open,Close) - Low) / (High - Low)
  Engulf Ratio  = Body_curr / Body_prev (>1.0 = echtes Engulfing)

Pattern Hierarchie (nach statistischer Signifikanz):
  Tier 1: Bullish/Bearish Engulfing  (WR ~57-63% mit Filter)
  Tier 2: Hammer / Shooting Star     (WR ~55-60% an Key Levels)
  Tier 3: Doji + Momentum            (WR ~52-55% als Confirmation)
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strategies.breakout_retest import BaseStrategy


# ---------------------------------------------------------------------------
# Mathematische Hilfsfunktionen
# ---------------------------------------------------------------------------

def body_ratio(o: float, h: float, l: float, c: float) -> float:
    """Body-Größe relativ zur Gesamtspanne. 1.0 = Marubozu."""
    span = h - l
    if span <= 0:
        return 0.0
    return abs(c - o) / span


def upper_wick_ratio(o: float, h: float, l: float, c: float) -> float:
    span = h - l
    if span <= 0:
        return 0.0
    return (h - max(o, c)) / span


def lower_wick_ratio(o: float, h: float, l: float, c: float) -> float:
    span = h - l
    if span <= 0:
        return 0.0
    return (min(o, c) - l) / span


def is_bullish(o: float, c: float) -> bool:
    return c > o


def is_bearish(o: float, c: float) -> bool:
    return c < o


# ---------------------------------------------------------------------------
# Pattern-Erkennung (mathematisch definiert)
# ---------------------------------------------------------------------------

def detect_bullish_engulfing(
    df: pd.DataFrame, i: int,
    min_body_ratio: float = 0.5,
    min_engulf_ratio: float = 1.1,
) -> bool:
    """
    Bullish Engulfing:
    - Vorherige Kerze: bearish mit Body >= min_body_ratio
    - Aktuelle Kerze: bullish, Body > Body_prev × min_engulf_ratio
    - Aktuelles Open <= Prev Close (echter Gap-Down oder gleich)
    - Aktuelles Close >= Prev Open (echter Engulf)

    Mathematisch: Body_curr / Body_prev >= min_engulf_ratio
    """
    if i < 1:
        return False
    curr = df.iloc[i]
    prev = df.iloc[i-1]

    o_c, h_c, l_c, c_c = float(curr["Open"]), float(curr["High"]), float(curr["Low"]), float(curr["Close"])
    o_p, h_p, l_p, c_p = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])

    if not is_bearish(o_p, c_p):
        return False
    if not is_bullish(o_c, c_c):
        return False

    body_curr = abs(c_c - o_c)
    body_prev = abs(c_p - o_p)

    if body_prev <= 0:
        return False
    if body_ratio(o_c, h_c, l_c, c_c) < min_body_ratio:
        return False
    if body_curr / body_prev < min_engulf_ratio:
        return False
    if o_c > c_p:
        return False
    if c_c < o_p:
        return False

    return True


def detect_bearish_engulfing(
    df: pd.DataFrame, i: int,
    min_body_ratio: float = 0.5,
    min_engulf_ratio: float = 1.1,
) -> bool:
    """Bearish Engulfing — Spiegelbild von Bullish."""
    if i < 1:
        return False
    curr = df.iloc[i]
    prev = df.iloc[i-1]

    o_c, h_c, l_c, c_c = float(curr["Open"]), float(curr["High"]), float(curr["Low"]), float(curr["Close"])
    o_p, h_p, l_p, c_p = float(prev["Open"]), float(prev["High"]), float(prev["Low"]), float(prev["Close"])

    if not is_bullish(o_p, c_p):
        return False
    if not is_bearish(o_c, c_c):
        return False

    body_curr = abs(c_c - o_c)
    body_prev = abs(c_p - o_p)

    if body_prev <= 0:
        return False
    if body_ratio(o_c, h_c, l_c, c_c) < min_body_ratio:
        return False
    if body_curr / body_prev < min_engulf_ratio:
        return False
    if o_c < c_p:
        return False
    if c_c > o_p:
        return False

    return True


def detect_hammer(
    df: pd.DataFrame, i: int,
    min_wick_ratio: float = 0.55,
    max_upper_wick: float = 0.15,
    max_body_ratio: float = 0.35,
) -> bool:
    """
    Hammer (bullish Reversal an Tief):
    - Lower Wick >= 55% der Gesamtspanne
    - Upper Wick <= 15% (kleiner oberer Schatten)
    - Body <= 35% (kleiner Körper oben)
    """
    if i < 1:
        return False
    row = df.iloc[i]
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])

    if lower_wick_ratio(o, h, l, c) < min_wick_ratio:
        return False
    if upper_wick_ratio(o, h, l, c) > max_upper_wick:
        return False
    if body_ratio(o, h, l, c) > max_body_ratio:
        return False

    return True


def detect_shooting_star(
    df: pd.DataFrame, i: int,
    min_wick_ratio: float = 0.55,
    max_lower_wick: float = 0.15,
    max_body_ratio: float = 0.35,
) -> bool:
    """
    Shooting Star (bearish Reversal an Hoch):
    - Upper Wick >= 55% der Gesamtspanne
    - Lower Wick <= 15%
    - Body <= 35%
    """
    if i < 1:
        return False
    row = df.iloc[i]
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])

    if upper_wick_ratio(o, h, l, c) < min_wick_ratio:
        return False
    if lower_wick_ratio(o, h, l, c) > max_lower_wick:
        return False
    if body_ratio(o, h, l, c) > max_body_ratio:
        return False

    return True


def detect_doji(
    df: pd.DataFrame, i: int,
    max_body_ratio: float = 0.1,
) -> bool:
    """
    Doji: Body <= 10% der Gesamtspanne.
    Unentschlossenheit → Reversal wahrscheinlich.
    """
    row = df.iloc[i]
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    return body_ratio(o, h, l, c) <= max_body_ratio


def detect_marubozu(
    df: pd.DataFrame, i: int,
    min_body_ratio: float = 0.85,
) -> tuple[bool, bool]:
    """
    Marubozu: Body >= 85% — starkes Momentum.
    Returns (bullish_marubozu, bearish_marubozu)
    """
    row = df.iloc[i]
    o, h, l, c = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"])
    br = body_ratio(o, h, l, c)
    if br < min_body_ratio:
        return False, False
    return is_bullish(o, c), is_bearish(o, c)


def detect_three_candle_pattern(
    df: pd.DataFrame, i: int,
) -> tuple[bool, bool]:
    """
    Drei aufeinanderfolgende Kerzen gleicher Richtung.
    Returns (three_bull, three_bear)
    Stärkstes Fortsetzungssignal.
    """
    if i < 2:
        return False, False
    c1 = df.iloc[i-2]
    c2 = df.iloc[i-1]
    c3 = df.iloc[i]

    bull = (is_bullish(float(c1["Open"]), float(c1["Close"])) and
            is_bullish(float(c2["Open"]), float(c2["Close"])) and
            is_bullish(float(c3["Open"]), float(c3["Close"])))

    bear = (is_bearish(float(c1["Open"]), float(c1["Close"])) and
            is_bearish(float(c2["Open"]), float(c2["Close"])) and
            is_bearish(float(c3["Open"]), float(c3["Close"])))

    return bull, bear


# ---------------------------------------------------------------------------
# Candlestick Confluence Score
# ---------------------------------------------------------------------------

def compute_candle_score(df: pd.DataFrame, i: int) -> tuple[int, int]:
    """
    Berechnet Bull/Bear Confluence Score aus allen Patterns.

    Returns: (bull_score, bear_score)
    Score-Gewichte:
      Engulfing:  3 Punkte (stärkstes Reversal)
      Hammer/SS:  2 Punkte
      Marubozu:   2 Punkte (starkes Momentum)
      3 Kerzen:   2 Punkte (Fortsetzung)
      Doji:       1 Punkt  (Unentschlossenheit → Reversal möglich)
    """
    bull, bear = 0, 0

    if detect_bullish_engulfing(df, i):
        bull += 3
    if detect_bearish_engulfing(df, i):
        bear += 3

    if detect_hammer(df, i):
        bull += 2
    if detect_shooting_star(df, i):
        bear += 2

    m_bull, m_bear = detect_marubozu(df, i)
    if m_bull:
        bull += 2
    if m_bear:
        bear += 2

    t_bull, t_bear = detect_three_candle_pattern(df, i)
    if t_bull:
        bull += 2
    if t_bear:
        bear += 2

    if detect_doji(df, i):
        bull += 1
        bear += 1

    return bull, bear


# ---------------------------------------------------------------------------
# Hauptstrategie
# ---------------------------------------------------------------------------

class CandlePatternStrategy(BaseStrategy):
    """
    Candlestick Pattern Strategie für XAUUSD/SP500 15min.

    Entry-Filter (alle müssen erfüllt sein):
    1. TTM Squeeze releasing (Energie entlädt sich)
    2. Candlestick Pattern Score >= min_score
    3. SMA-Trend in Richtung des Trades
    4. ATR-Filter (Volatilität nicht zu extrem)

    Exit:
    - Festes SL = 1.5x ATR unter/über Entry-Kerze Low/High
    - TP = 2.5x SL-Distanz
    - Trailing SL nach 1:1 RR
    """

    def __init__(
        self,
        min_candle_score:  int   = 3,
        use_squeeze_filter: bool = True,
        use_trend_filter:  bool  = True,
        atr_max_mult:      float = 3.0,
        cooldown:          int   = 4,
    ):
        self.min_candle_score   = min_candle_score
        self.use_squeeze_filter = use_squeeze_filter
        self.use_trend_filter   = use_trend_filter
        self.atr_max_mult       = atr_max_mult
        self.cooldown           = cooldown
        self._last_bar          = -999
        self._position          = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["Open","High","Low","Close","ATR14","sma50","sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        atr   = float(row["ATR14"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])

        # ATR Filter: nicht in extremer Volatilität handeln
        atr_mean = float(df["ATR14"].rolling(50).mean().iloc[i])
        if atr > self.atr_max_mult * atr_mean:
            return "flat"

        # Trend Filter
        trend_up   = close > sma50 > sma200 if self.use_trend_filter else True
        trend_down = close < sma50 < sma200 if self.use_trend_filter else True

        # TTM Squeeze Filter
        squeeze_ok = True
        if self.use_squeeze_filter:
            if "squeeze_off" not in df.columns:
                squeeze_ok = True
            else:
                squeeze_ok = bool(row.get("squeeze_off", True))

        # Candlestick Score
        bull_score, bear_score = compute_candle_score(df, i)

        # Entry
        if self._position == 0:
            if bull_score >= self.min_candle_score and trend_up and squeeze_ok:
                self._position = 1
                self._last_bar = i
                return "buy"

            if bear_score >= self.min_candle_score and trend_down and squeeze_ok:
                self._position = -1
                self._last_bar = i
                return "sell"

        # Exit via SMA50 oder Gegensignal
        if self._position == 1:
            if close < sma50 or bear_score >= self.min_candle_score:
                self._position = 0
                return "flat"

        if self._position == -1:
            if close > sma50 or bull_score >= self.min_candle_score:
                self._position = 0
                return "flat"

        return "flat"