"""
Breakout & Retest Strategy with SMC Filter
==========================================
Combines three Almanac-validated approaches:
  1. Breakout & Retest of key swing levels
  2. Trend filter via SMA50/SMA200 (HTF bias)
  3. MACD confirmation on entry timeframe
  4. Almanac Best Six Months bias (optional, applied by backtester)

Entry logic
-----------
LONG:
  - Price above SMA50 and SMA200 (uptrend bias)
  - Recent swing high broken (last N bars)
  - Price retests the broken level (±ATR * retest_tolerance)
  - MACD histogram positive (bullish momentum)
  - RSI between 40–70 (not overbought, not in panic)

SHORT:
  - Price below SMA50 and SMA200 (downtrend bias)
  - Recent swing low broken
  - Price retests the broken level
  - MACD histogram negative
  - RSI between 30–60

Exit: via SL/TP in the backtester engine (ATR-based, 1:3 RR minimum).
"""

import pandas as pd
import numpy as np


class BaseStrategy:
    """Minimal interface every strategy must implement."""

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        """
        Return one of: 'buy', 'sell', 'flat'
        df: full OHLCV + indicator DataFrame
        i:  current bar index
        """
        raise NotImplementedError


class BreakoutRetestStrategy(BaseStrategy):
    """
    Breakout & Retest with SMC trend filter.
    Designed for daily bars on NAS100, DAX, GOLD, EURUSD.
    """

    def __init__(
        self,
        swing_lookback:     int   = 20,    # bars to look back for swing high/low
        retest_tolerance:   float = 0.3,   # fraction of ATR for retest zone
        rsi_long_max:       float = 70,    # don't buy overbought
        rsi_short_min:      float = 30,    # don't sell oversold
        require_macd:       bool  = True,  # require MACD confirmation
        trend_filter:       str   = "sma", # "sma" | "none"
        cooldown_bars:      int   = 3,     # bars between signals
    ):
        self.swing_lookback   = swing_lookback
        self.retest_tolerance = retest_tolerance
        self.rsi_long_max     = rsi_long_max
        self.rsi_short_min    = rsi_short_min
        self.require_macd     = require_macd
        self.trend_filter     = trend_filter
        self.cooldown_bars    = cooldown_bars
        self._last_signal_bar = -999

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < max(self.swing_lookback + 5, 200):
            return "flat"

        # Cooldown check
        if i - self._last_signal_bar < self.cooldown_bars:
            return "flat"

        row   = df.iloc[i]
        close = float(row["Close"])

        # Guard: required indicators present
        for col in ["ATR14", "RSI14", "MACD", "MACD_signal", "SMA50", "SMA200"]:
            if col not in df.columns or pd.isna(row.get(col)):
                return "flat"

        atr        = float(row["ATR14"])
        rsi        = float(row["RSI14"])
        macd       = float(row["MACD"])
        macd_sig   = float(row["MACD_signal"])
        sma50      = float(row["SMA50"])
        sma200     = float(row["SMA200"])

        # Trend filter
        if self.trend_filter == "sma":
            uptrend   = close > sma50 > sma200
            downtrend = close < sma50 < sma200
        else:
            uptrend = downtrend = True

        # Swing levels: use bars BEFORE the last 2 to detect breakout properly.
        # Level window: [i - swing_lookback - 2 : i - 2]  (established structure)
        # Breakout check: did bar (i-1) close beyond that level?
        # Retest check:   does current bar (i) return to that level?
        level_slice = df.iloc[max(0, i - self.swing_lookback - 2) : i - 1]
        swing_high  = float(level_slice["High"].max())
        swing_low   = float(level_slice["Low"].min())

        prev_close  = float(df.iloc[i - 1]["Close"])
        retest_band = atr * self.retest_tolerance

        # ------ LONG setup ------
        if uptrend:
            # Bar i-1 broke above swing high (breakout candle)
            broke_high = prev_close > swing_high

            # Current bar pulled back to retest the broken level
            retesting_high = (
                close >= swing_high - retest_band and
                close <= swing_high + retest_band * 2
            )

            macd_bull = macd > macd_sig if self.require_macd else True
            rsi_ok    = rsi < self.rsi_long_max and rsi > 30

            if broke_high and retesting_high and macd_bull and rsi_ok:
                self._last_signal_bar = i
                return "buy"

        # ------ SHORT setup ------
        if downtrend:
            # Bar i-1 broke below swing low
            broke_low = prev_close < swing_low

            # Current bar pulled back up to retest the broken level
            retesting_low = (
                close >= swing_low - retest_band * 2 and
                close <= swing_low + retest_band
            )

            macd_bear = macd < macd_sig if self.require_macd else True
            rsi_ok    = rsi > self.rsi_short_min and rsi < 70

            if broke_low and retesting_low and macd_bear and rsi_ok:
                self._last_signal_bar = i
                return "sell"

        return "flat"


class BestSixMonthsMACD(BaseStrategy):
    """
    Pure Almanac strategy: Long-only during Best Six Months (Nov–Apr),
    timed with MACD crossover entries/exits.
    Simple, historically proven, ~75-year track record.
    """

    def __init__(self):
        self._in_trade  = False
        self._look_buy  = False  # looking for entry (Oct onwards)
        self._look_sell = False  # looking for exit (Apr onwards)

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 30:
            return "flat"

        row   = df.iloc[i]
        month = df.index[i].month

        if "MACD" not in df.columns:
            return "flat"

        macd     = float(row["MACD"])
        macd_sig = float(row["MACD_signal"])
        prev_m   = float(df["MACD"].iloc[i - 1])
        prev_s   = float(df["MACD_signal"].iloc[i - 1])

        bull_cross = (macd > macd_sig) and (prev_m <= prev_s)
        bear_cross = (macd < macd_sig) and (prev_m >= prev_s)

        # Start watching for BUY from October
        if month == 10:
            self._look_buy  = True
            self._look_sell = False

        # Start watching for SELL from April
        if month == 4:
            self._look_sell = True

        # Hard exit: last trading day of May
        if month == 5 and self._in_trade:
            self._in_trade = False
            return "flat"  # engine handles EOD close

        if self._look_buy and not self._in_trade:
            if bull_cross or (month == 11 and macd > macd_sig):
                self._in_trade  = True
                self._look_buy  = False
                self._look_sell = False
                return "buy"

        if self._look_sell and self._in_trade:
            if bear_cross:
                self._in_trade  = False
                self._look_sell = False
                return "flat"

        return "flat"
