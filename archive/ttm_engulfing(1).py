"""
TTM Breakout Strategy
======================
Based on John Carter's TTM Squeeze (Mastering the Trade, Chapter 11).

Concept:
    Bollinger Bands inside Keltner Channels = market compressing energy.
    When BB expands past KC (squeeze release), a large move is imminent.
    We enter when price breaks the high/low of the compression zone.

Architecture (State Machine):
    [Squeeze ON]  → count bars, record zone High/Low
    [Squeeze OFF] → open execution window (window_bars)
    [In Window]   → breakout above/below zone + momentum + HTF EMA
    [Entry]       → ATR-based SL/TP, window closes

Fixed constants (not optimized — prevents overfitting):
    TP = 2.0 × SL   → Break-even at 33% Win Rate

Optimizable parameters (only 3 → 18 combinations):
    min_squeeze_bars : minimum bars in squeeze (5, 10, 15)
    atr_sl_mult      : SL multiplier (1.8, 2.2, 2.6)
    cooldown         : bars to wait after trade (4, 6)
"""

from __future__ import annotations
import pandas as pd
from strategies.base import BaseStrategy

_TP_RR = 2.0   # Take Profit = 2.0 × SL distance


class TTMBreakoutStrategy(BaseStrategy):

    def __init__(
        self,
        min_squeeze_bars: int   = 5,
        atr_sl_mult:      float = 2.2,
        cooldown:         int   = 4,
        window_bars:      int   = 8,
    ):
        super().__init__()
        self.min_squeeze_bars = min_squeeze_bars
        self.atr_sl_mult      = atr_sl_mult
        self.cooldown         = cooldown
        self.window_bars      = window_bars

        self._last_bar      = -999
        self._squeeze_count = 0
        self._window_open   = False
        self._window_expiry = -1
        self._zone_high     = 0.0
        self._zone_low      = 0.0

    def reset(self) -> None:
        """Engine calls this after every trade."""
        super().reset()
        self._last_bar      = -999
        self._squeeze_count = 0
        self._window_open   = False
        self._window_expiry = -1
        self._zone_high     = 0.0
        self._zone_low      = 0.0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 50 or i - self._last_bar < self.cooldown:
            return "flat"

        # Require all indicators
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

        # Skip during volatility spikes (news events)
        atr_avg = df["ATR14"].rolling(50).mean().iloc[i]
        if pd.notna(atr_avg) and atr > 4.0 * float(atr_avg):
            return "flat"

        # 4H EMA macro direction filter
        macro_bull = close > htf_ema
        macro_bear = close < htf_ema

        # ── State Machine ─────────────────────────────────────────────
        if squeeze_on:
            # Accumulate compression bars
            self._squeeze_count += 1
        else:
            if squeeze_off and self._squeeze_count >= self.min_squeeze_bars:
                # Squeeze released → record zone and open execution window
                lookback        = max(5, self._squeeze_count)
                start           = max(0, i - lookback)
                self._zone_high = float(df["High"].iloc[start:i].max())
                self._zone_low  = float(df["Low"].iloc[start:i].min())
                self._window_open   = True
                self._window_expiry = i + self.window_bars
            self._squeeze_count = 0

        # Close execution window if expired
        if self._window_open and i > self._window_expiry:
            self._window_open = False

        # ── Entry: Breakout of squeeze zone ───────────────────────────
        if self._window_open and self._zone_high > 0:

            # Long: price breaks above compression ceiling
            if close > self._zone_high and mom > 0 and macro_bull:
                sl_dist           = self.atr_sl_mult * atr
                self._sl          = close - sl_dist
                self._tp          = close + _TP_RR * sl_dist
                self._position    = 1
                self._last_bar    = i
                self._window_open = False
                return "buy"

            # Short: price breaks below compression floor
            if close < self._zone_low and mom < 0 and macro_bear:
                sl_dist           = self.atr_sl_mult * atr
                self._sl          = close + sl_dist
                self._tp          = close - _TP_RR * sl_dist
                self._position    = -1
                self._last_bar    = i
                self._window_open = False
                return "sell"

        return "flat"
