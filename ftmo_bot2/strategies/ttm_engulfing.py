"""
TTM Engulfing Strategie — Clean State Machine
===============================================
Fix: Kein dualer Exit mehr — Engine ist allein verantwortlich.
     Strategy.generate_signal() nur für Entry-Logik.
     reset() wird vom Engine nach jedem Trade aufgerufen.
"""

from __future__ import annotations
import pandas as pd
from strategies.base import BaseStrategy

_MIN_BODY   = 0.5
_MIN_ENGULF = 1.1
_TP_RR      = 2.0


def _bull_engulf(df: pd.DataFrame, i: int) -> bool:
    if i < 1: return False
    c=df.iloc[i]; p=df.iloc[i-1]
    oc=float(c["Open"]); cc=float(c["Close"])
    hc=float(c["High"]); lc=float(c["Low"])
    op=float(p["Open"]); cp=float(p["Close"])
    if cp>=op or cc<=oc: return False
    span=hc-lc
    if span<=0: return False
    bc=abs(cc-oc); bp=abs(cp-op)
    if bp<=0 or bc/span<_MIN_BODY or bc/bp<_MIN_ENGULF: return False
    return oc<=cp and cc>=op


def _bear_engulf(df: pd.DataFrame, i: int) -> bool:
    if i < 1: return False
    c=df.iloc[i]; p=df.iloc[i-1]
    oc=float(c["Open"]); cc=float(c["Close"])
    hc=float(c["High"]); lc=float(c["Low"])
    op=float(p["Open"]); cp=float(p["Close"])
    if cp<=op or cc>=oc: return False
    span=hc-lc
    if span<=0: return False
    bc=abs(cc-oc); bp=abs(cp-op)
    if bp<=0 or bc/span<_MIN_BODY or bc/bp<_MIN_ENGULF: return False
    return oc>=cp and cc<=op


class TTMEngulfingStrategy(BaseStrategy):
    """
    State Machine:
    1. Squeeze ON  → counter++
    2. Squeeze OFF → 5-Bar Execution Window öffnet
    3. Im Window   → Engulfing + Momentum + HTF EMA → Entry
    4. Engine      → verwaltet Exit (SL/TP) + ruft reset() auf
    """

    def __init__(
        self,
        min_squeeze_bars: int   = 3,
        atr_sl_mult:      float = 2.2,
        cooldown:         int   = 4,
        window_bars:      int   = 5,
    ):
        super().__init__()
        self.min_squeeze_bars = min_squeeze_bars
        self.atr_sl_mult      = atr_sl_mult
        self.cooldown         = cooldown
        self.window_bars      = window_bars
        self._last_bar        = -999
        self._squeeze_count   = 0
        self._window_open     = False
        self._window_expiry   = -1

    def reset(self) -> None:
        """Engine ruft dies nach jedem Trade auf."""
        super().reset()
        self._last_bar      = -999
        self._squeeze_count = 0
        self._window_open   = False
        self._window_expiry = -1

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        """Nur Entry-Logik — kein Exit hier."""
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        needed = ["squeeze_on","squeeze_off","momentum",
                  "mom_rising","ATR14","HTF_EMA200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row        = df.iloc[i]
        close      = float(row["Close"])
        atr        = float(row["ATR14"])
        squeeze_on = bool(row["squeeze_on"])
        squeeze_off= bool(row["squeeze_off"])
        mom        = float(row["momentum"])
        mom_rising = bool(row["mom_rising"])
        htf_ema    = float(row["HTF_EMA200"])

        # ATR Spike Filter
        atr_avg = df["ATR14"].rolling(50).mean().iloc[i]
        if pd.notna(atr_avg) and atr > 4.0 * float(atr_avg):
            return "flat"

        macro_bull = close > htf_ema
        macro_bear = close < htf_ema

        # State Machine: Squeeze Tracking
        if squeeze_on:
            self._squeeze_count += 1
        else:
            if squeeze_off and self._squeeze_count >= self.min_squeeze_bars:
                self._window_open   = True
                self._window_expiry = i + self.window_bars
            self._squeeze_count = 0

        # Window ablaufen
        if self._window_open and i > self._window_expiry:
            self._window_open = False

        # Entry im Execution Window
        if self._window_open:

            if mom > 0 and mom_rising and macro_bull and _bull_engulf(df, i):
                sl_dist           = self.atr_sl_mult * atr
                self._sl          = close - sl_dist
                self._tp          = close + _TP_RR * sl_dist
                self._position    = 1
                self._last_bar    = i
                self._window_open = False
                return "buy"

            if mom < 0 and not mom_rising and macro_bear and _bear_engulf(df, i):
                sl_dist           = self.atr_sl_mult * atr
                self._sl          = close + sl_dist
                self._tp          = close - _TP_RR * sl_dist
                self._position    = -1
                self._last_bar    = i
                self._window_open = False
                return "sell"

        return "flat"
