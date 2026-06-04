"""
TTM Squeeze Strategie — Korrigierte Version
=============================================
Fixes:
1. Squeeze Counter Bug behoben (squeeze_release korrekt berechnet)
2. Candlestick Engulfing als Trigger-Layer integriert
3. Exit nur via ATR Stop/TP — kein Momentum-Exit (verhindert frühzeitige Ausstiege)

Architektur:
  [Filter]  Murphy V2 H4 Regime  → Makro-Richtung
  [Setup]   TTM Squeeze          → Energie-Kompression bestätigt
  [Trigger] Engulfing Pattern    → Präziser Entry

Optimierbare Parameter (nur 4 → 16 Kombinationen):
  min_squeeze_bars : Mindest-Bars im Squeeze (3, 5)
  use_engulf_filter: Engulfing als Trigger required (True, False)
  atr_sl_mult      : SL Multiplikator (1.8, 2.2)
  cooldown         : Pause in Bars (4, 6)
"""

from __future__ import annotations
import pandas as pd
import numpy as np
import sys
import os
sys.path.insert(0, '.')
from strategies.breakout_retest import BaseStrategy

# ---------------------------------------------------------------------------
# Fixe Konstanten
# ---------------------------------------------------------------------------
MIN_BODY_RATIO   = 0.5
MIN_ENGULF_RATIO = 1.1
TP_RR            = 2.0   # TP = 2.0 × SL


# ---------------------------------------------------------------------------
# Engulfing Pattern (Tier 1 only)
# ---------------------------------------------------------------------------

def detect_bullish_engulfing(df: pd.DataFrame, i: int) -> bool:
    if i < 1:
        return False
    c  = df.iloc[i];  p  = df.iloc[i - 1]
    oc = float(c["Open"]); cc = float(c["Close"])
    hc = float(c["High"]); lc = float(c["Low"])
    op = float(p["Open"]); cp = float(p["Close"])
    if cp >= op: return False
    if cc <= oc: return False
    span = hc - lc
    if span <= 0: return False
    bc = abs(cc - oc); bp = abs(cp - op)
    if bp <= 0: return False
    if bc / span < MIN_BODY_RATIO:   return False
    if bc / bp   < MIN_ENGULF_RATIO: return False
    if oc > cp:  return False
    if cc < op:  return False
    return True


def detect_bearish_engulfing(df: pd.DataFrame, i: int) -> bool:
    if i < 1:
        return False
    c  = df.iloc[i];  p  = df.iloc[i - 1]
    oc = float(c["Open"]); cc = float(c["Close"])
    hc = float(c["High"]); lc = float(c["Low"])
    op = float(p["Open"]); cp = float(p["Close"])
    if cp <= op: return False
    if cc >= oc: return False
    span = hc - lc
    if span <= 0: return False
    bc = abs(cc - oc); bp = abs(cp - op)
    if bp <= 0: return False
    if bc / span < MIN_BODY_RATIO:   return False
    if bc / bp   < MIN_ENGULF_RATIO: return False
    if oc < cp:  return False
    if cc > op:  return False
    return True


# ---------------------------------------------------------------------------
# TTM Squeeze Indikatoren
# ---------------------------------------------------------------------------

def compute_ttm_squeeze(
    df: pd.DataFrame,
    bb_period:  int   = 20,
    bb_mult:    float = 2.0,
    kc_period:  int   = 20,
    kc_mult:    float = 1.5,
    mom_period: int   = 12,
) -> pd.DataFrame:
    df    = df.copy()
    close = df["Close"]; high = df["High"]; low = df["Low"]

    # Bollinger Bands
    bb_mid   = close.rolling(bb_period).mean()
    bb_std   = close.rolling(bb_period).std()
    bb_upper = bb_mid + bb_mult * bb_std
    bb_lower = bb_mid - bb_mult * bb_std

    # Keltner Channels
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low  - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr      = tr.rolling(kc_period).mean()
    kc_mid   = close.ewm(span=kc_period).mean()
    kc_upper = kc_mid + kc_mult * atr
    kc_lower = kc_mid - kc_mult * atr

    df["squeeze_on"]  = (bb_upper < kc_upper) & (bb_lower > kc_lower)
    df["squeeze_off"] = ~df["squeeze_on"]

    # Momentum via Linear Regression (vektorisiert)
    highest = high.rolling(mom_period).max()
    lowest  = low.rolling(mom_period).min()
    delta   = close - ((highest + lowest) / 2 + (bb_upper + bb_lower) / 2) / 2

    x      = np.arange(mom_period)
    x_mean = x.mean()
    x_var  = ((x - x_mean) ** 2).sum()

    def _lr(y):
        if np.isnan(y).any():
            return np.nan
        slope = ((x - x_mean) * (y - y.mean())).sum() / x_var
        return slope * (mom_period - 1) + (y.mean() - slope * x_mean)

    df["momentum"]    = delta.rolling(mom_period).apply(_lr, raw=True)
    df["mom_rising"]  = df["momentum"] > df["momentum"].shift(1)
    df["mom_falling"] = df["momentum"] < df["momentum"].shift(1)

    return df


# ---------------------------------------------------------------------------
# Hauptstrategie
# ---------------------------------------------------------------------------

class TTMEngulfingStrategy(BaseStrategy):
    """
    TTM Squeeze + Engulfing Entry.

    Squeeze Counter Fix:
      squeeze_release wird BEVOR dem Reset berechnet
      → kein falsches Over-Trading mehr

    Exit:
      Nur via ATR SL/TP — kein Momentum-Exit
      → Gold braucht Zeit nach Squeeze-Release
    """

    def __init__(
        self,
        min_squeeze_bars:  int   = 3,
        use_engulf_filter: bool  = True,
        atr_sl_mult:       float = 2.2,
        cooldown:          int   = 4,
        use_trend_filter:  bool  = True,
    ):
        self.min_squeeze_bars  = min_squeeze_bars
        self.use_engulf_filter = use_engulf_filter
        self.atr_sl_mult       = atr_sl_mult
        self.cooldown          = cooldown
        self.use_trend_filter  = use_trend_filter

        self._last_bar       = -999
        self._position       = 0
        self._sl             = 0.0
        self._tp             = 0.0
        self._tp1            = 0.0
        self._tp2            = 0.0 
        self._squeeze_count  = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["squeeze_on", "squeeze_off", "momentum",
                  "mom_rising", "ATR14", "sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row        = df.iloc[i]
        close      = float(row["Close"])
        atr        = float(row["ATR14"])
        squeeze_on = bool(row["squeeze_on"])
        squeeze_off = bool(row["squeeze_off"])
        mom        = float(row["momentum"])
        mom_rising = bool(row["mom_rising"])

        # ATR Plausibilitäts-Check
        atr_mean = df["ATR14"].rolling(50).mean().iloc[i]
        if not pd.isna(atr_mean) and atr > 4.0 * float(atr_mean):
            return "flat"

        # Trend Filter
        sma200     = float(row["sma200"])
        trend_up   = close > sma200 if self.use_trend_filter else True
        trend_down = close < sma200 if self.use_trend_filter else True

        # === FIX: Squeeze Counter korrekt ===
        if squeeze_on:
            self._squeeze_count += 1
            squeeze_release = False
        else:
            # squeeze_release BEVOR Reset berechnen
            squeeze_release      = (
                self._squeeze_count >= self.min_squeeze_bars
            ) and squeeze_off
            self._squeeze_count  = 0   # Sicherer Reset nach Berechnung

        # === OFFENE POSITION MANAGEN (nur ATR SL/TP — kein Momentum-Exit) ===
        if self._position == 1:
            if close <= self._sl or close >= self._tp:
                self._position = 0
                return "flat"
            return "flat"

        if self._position == -1:
            if close >= self._sl or close <= self._tp:
                self._position = 0
                return "flat"
            return "flat"

        # === ENTRY ===
        if self._position == 0 and squeeze_release:

            # Long: Squeeze release + positives Momentum + Trend up
            if mom > 0 and mom_rising and trend_up:
                engulf_ok = (detect_bullish_engulfing(df, i)
                             if self.use_engulf_filter else True)
                if engulf_ok:
                    sl_dist        = self.atr_sl_mult * atr
                    self._position = 1
                    self._last_bar = i
                    self._sl       = close - sl_dist
                    self._tp       = close + TP_RR * sl_dist
                    return "buy"

            # Short: Squeeze release + negatives Momentum + Trend down
            if mom < 0 and not mom_rising and trend_down:
                engulf_ok = (detect_bearish_engulfing(df, i)
                             if self.use_engulf_filter else True)
                if engulf_ok:
                    sl_dist        = self.atr_sl_mult * atr
                    self._position = -1
                    self._last_bar = i
                    self._sl       = close + sl_dist
                    self._tp       = close - TP_RR * sl_dist
                    return "sell"

        return "flat"
