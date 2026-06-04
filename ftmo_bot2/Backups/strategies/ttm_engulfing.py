"""
TTM Engulfing Strategie
========================
Setup:   TTM Squeeze (Energie-Kompression)
Trigger: Bullish/Bearish Engulfing Pattern
Filter:  4H EMA Macro-Richtung

Fixe Konstanten (nicht optimiert):
  MIN_BODY_RATIO   = 0.5
  MIN_ENGULF_RATIO = 1.1
  SL               = 2.2 × ATR14
  TP               = 2.0 × SL  (RR 1:2, Break-even bei 33% WR)

Optimierbare Parameter (nur 3 → 12 Kombinationen):
  min_squeeze_bars : Mindest-Bars im Squeeze (3, 5, 8)
  atr_sl_mult      : SL-Multiplikator (1.8, 2.2, 2.6)
  cooldown         : Pause in Bars nach Trade (4, 6)
"""

from __future__ import annotations
import pandas as pd
from strategies.base import BaseStrategy

# Fixe Konstanten
_MIN_BODY   = 0.5
_MIN_ENGULF = 1.1
_TP_RR      = 2.0


def _bull_engulf(df: pd.DataFrame, i: int) -> bool:
    if i < 1:
        return False
    c = df.iloc[i];   p = df.iloc[i - 1]
    oc = float(c["Open"]); cc = float(c["Close"])
    hc = float(c["High"]); lc = float(c["Low"])
    op = float(p["Open"]); cp = float(p["Close"])
    if cp >= op or cc <= oc:
        return False
    span = hc - lc
    if span <= 0:
        return False
    bc = abs(cc - oc);  bp = abs(cp - op)
    if bp <= 0 or bc / span < _MIN_BODY or bc / bp < _MIN_ENGULF:
        return False
    return oc <= cp and cc >= op


def _bear_engulf(df: pd.DataFrame, i: int) -> bool:
    if i < 1:
        return False
    c = df.iloc[i];   p = df.iloc[i - 1]
    oc = float(c["Open"]); cc = float(c["Close"])
    hc = float(c["High"]); lc = float(c["Low"])
    op = float(p["Open"]); cp = float(p["Close"])
    if cp <= op or cc >= oc:
        return False
    span = hc - lc
    if span <= 0:
        return False
    bc = abs(cc - oc);  bp = abs(cp - op)
    if bp <= 0 or bc / span < _MIN_BODY or bc / bp < _MIN_ENGULF:
        return False
    return oc >= cp and cc <= op


class TTMEngulfingStrategy(BaseStrategy):

    def __init__(
        self,
        min_squeeze_bars: int   = 3,
        atr_sl_mult:      float = 2.2,
        cooldown:         int   = 4,
    ):
        super().__init__()
        self.min_squeeze_bars = min_squeeze_bars
        self.atr_sl_mult      = atr_sl_mult
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._squeeze_count   = 0

    def reset(self) -> None:
        super().reset()
        self._last_bar      = -999
        self._squeeze_count = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["squeeze_on", "squeeze_off", "momentum",
                  "mom_rising", "ATR14", "HTF_EMA200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row         = df.iloc[i]
        close       = float(row["Close"])
        atr         = float(row["ATR14"])
        squeeze_on  = bool(row["squeeze_on"])
        squeeze_off = bool(row["squeeze_off"])
        mom         = float(row["momentum"])
        mom_rising  = bool(row["mom_rising"])
        htf_ema     = float(row["HTF_EMA200"])

        # ATR Plausibilität — kein Handel bei Nachrichten-Spikes
        atr_avg = df["ATR14"].rolling(50).mean().iloc[i]
        if pd.notna(atr_avg) and atr > 4.0 * float(atr_avg):
            return "flat"

        # Macro-Filter: 4H EMA Richtung
        macro_bull = close > htf_ema
        macro_bear = close < htf_ema

        # Squeeze Counter — FIX: release VOR dem Reset berechnen
        if squeeze_on:
            self._squeeze_count += 1
            squeeze_release = False
        else:
            squeeze_release     = (self._squeeze_count >= self.min_squeeze_bars) and squeeze_off
            self._squeeze_count = 0

        # Offene Position: nur SL/TP Exit
        if self._position == 1:
            if close <= self._sl or close >= self._tp:
                self._position = 0
            return "flat"

        if self._position == -1:
            if close >= self._sl or close <= self._tp:
                self._position = 0
            return "flat"

        # Entry: Squeeze Release + Engulfing + Macro-Filter
        if self._position == 0 and squeeze_release:

            if mom > 0 and mom_rising and macro_bull and _bull_engulf(df, i):
                sl_dist        = self.atr_sl_mult * atr
                self._sl       = close - sl_dist
                self._tp       = close + _TP_RR * sl_dist
                self._position = 1
                self._last_bar = i
                return "buy"

            if mom < 0 and not mom_rising and macro_bear and _bear_engulf(df, i):
                sl_dist        = self.atr_sl_mult * atr
                self._sl       = close + sl_dist
                self._tp       = close - _TP_RR * sl_dist
                self._position = -1
                self._last_bar = i
                return "sell"

        return "flat"
