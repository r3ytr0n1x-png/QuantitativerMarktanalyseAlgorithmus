"""
SMC Multi-Timeframe Signal Engine
==================================
Smart Money Concepts signal detection across three timeframes:

  HTF (H4 / Daily) → Market Structure & Bias
  MTF (H1)         → Supply / Demand Zones + Fair Value Gaps (FVG)
  LTF (M15 / M5)   → Change of Character (CHoCH) + Order Block entry

Pipeline:
  1. HTF:  determine trend (HH/HL = bullish, LH/LL = bearish)
  2. MTF:  find unmitigated supply/demand zones + FVGs near price
  3. LTF:  wait for CHoCH as confirmation signal
  4. ENTRY: price touches zone + LTF confirmation → signal
  5. RISK:  SL below zone, TP at next HTF level (min 1:3 RR)

References:
  - Supply & Demand: ICT / Inner Circle Trader concepts
  - Market structure: Higher Highs / Higher Lows, Break of Structure (BOS)
  - Fair Value Gap (FVG): 3-candle imbalance
  - Order Block: last bearish candle before bullish move (or vice versa)
  - Change of Character (CHoCH): first opposing BOS after a swing
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from data.fetcher import add_basic_indicators


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Zone:
    """A supply or demand zone."""
    zone_type:    str          # "demand" | "supply"
    top:          float
    bottom:       float
    formed_at:    pd.Timestamp
    mitigated:    bool = False
    mitigation_at: Optional[pd.Timestamp] = None
    strength:     float = 1.0   # 1.0 = normal, 2.0 = strong (multiple tests)

    @property
    def midpoint(self) -> float:
        return (self.top + self.bottom) / 2

    @property
    def size(self) -> float:
        return self.top - self.bottom

    def contains(self, price: float) -> bool:
        return self.bottom <= price <= self.top

    def is_near(self, price: float, buffer_pct: float = 0.001) -> bool:
        buf = self.size * buffer_pct * 10
        return (self.bottom - buf) <= price <= (self.top + buf)


@dataclass
class FairValueGap:
    """3-candle imbalance — price tends to return to fill it."""
    gap_type:  str           # "bullish_fvg" | "bearish_fvg"
    top:       float
    bottom:    float
    formed_at: pd.Timestamp
    filled:    bool = False

    def contains(self, price: float) -> bool:
        return self.bottom <= price <= self.top


@dataclass
class SwingPoint:
    price:   float
    time:    pd.Timestamp
    kind:    str   # "HH" | "HL" | "LH" | "LL"


@dataclass
class SMCSignal:
    """A complete SMC trade signal ready for risk management."""
    symbol:        str
    direction:     str          # "buy" | "sell"
    signal_time:   pd.Timestamp
    entry_price:   float
    stop_loss:     float
    take_profit:   float
    confluence:    list[str]    # reasons the signal fired
    htf_bias:      str          # "bullish" | "bearish" | "neutral"
    zone:          Optional[Zone] = None
    fvg:           Optional[FairValueGap] = None
    score:         int = 0      # 1–5 confluence score

    @property
    def risk_reward(self) -> float:
        sl_dist = abs(self.entry_price - self.stop_loss)
        tp_dist = abs(self.take_profit - self.entry_price)
        return tp_dist / sl_dist if sl_dist > 0 else 0.0

    @property
    def is_valid(self) -> bool:
        return self.risk_reward >= 3.0 and self.score >= 2


# ---------------------------------------------------------------------------
# Structure analysis helpers
# ---------------------------------------------------------------------------

def find_swing_highs_lows(
    df: pd.DataFrame,
    left_bars:  int = 5,
    right_bars: int = 5,
) -> tuple[list[dict], list[dict]]:
    """
    Identify significant swing highs and lows using a fractal approach.
    A swing high at bar i means: df.High[i] > all High[i-left:i] and all High[i:i+right].
    """
    highs, lows = [], []
    n = len(df)

    for i in range(left_bars, n - right_bars):
        # Swing high
        if all(df["High"].iloc[i] >= df["High"].iloc[i - j] for j in range(1, left_bars + 1)) and \
           all(df["High"].iloc[i] >= df["High"].iloc[i + j] for j in range(1, right_bars + 1)):
            highs.append({"price": float(df["High"].iloc[i]), "time": df.index[i], "bar": i})

        # Swing low
        if all(df["Low"].iloc[i] <= df["Low"].iloc[i - j] for j in range(1, left_bars + 1)) and \
           all(df["Low"].iloc[i] <= df["Low"].iloc[i + j] for j in range(1, right_bars + 1)):
            lows.append({"price": float(df["Low"].iloc[i]), "time": df.index[i], "bar": i})

    return highs, lows


def classify_market_structure(
    highs: list[dict],
    lows:  list[dict],
    lookback: int = 4,
) -> str:
    """
    Classify HTF market structure from recent swing highs/lows.
    Returns: "bullish" | "bearish" | "neutral"
    """
    if len(highs) < 2 or len(lows) < 2:
        return "neutral"

    recent_highs = sorted(highs, key=lambda x: x["time"])[-lookback:]
    recent_lows  = sorted(lows,  key=lambda x: x["time"])[-lookback:]

    hh = all(recent_highs[i]["price"] > recent_highs[i-1]["price"]
             for i in range(1, len(recent_highs)))
    hl = all(recent_lows[i]["price"]  > recent_lows[i-1]["price"]
             for i in range(1, len(recent_lows)))
    lh = all(recent_highs[i]["price"] < recent_highs[i-1]["price"]
             for i in range(1, len(recent_highs)))
    ll = all(recent_lows[i]["price"]  < recent_lows[i-1]["price"]
             for i in range(1, len(recent_lows)))

    if hh and hl:
        return "bullish"
    if lh and ll:
        return "bearish"
    if hh or hl:
        return "bullish"
    if lh or ll:
        return "bearish"
    return "neutral"


# ---------------------------------------------------------------------------
# Zone detection
# ---------------------------------------------------------------------------

def find_supply_demand_zones(
    df: pd.DataFrame,
    swing_left:  int = 5,
    swing_right: int = 3,
    zone_multiplier: float = 1.5,  # zone height = ATR * multiplier
) -> list[Zone]:
    """
    Identify supply and demand zones from swing points + order blocks.

    Demand zone: last bearish candle(s) before a strong bullish impulse
    Supply zone: last bullish candle(s) before a strong bearish impulse
    """
    zones: list[Zone] = []
    atr   = df["ATR14"] if "ATR14" in df.columns else (df["High"] - df["Low"]).rolling(14).mean()
    n     = len(df)

    highs, lows = find_swing_highs_lows(df, swing_left, swing_right)
    high_bars = {h["bar"] for h in highs}
    low_bars  = {l["bar"] for l in lows}

    for i in range(swing_left + 1, n - swing_right - 1):
        bar_atr = float(atr.iloc[i]) if not pd.isna(atr.iloc[i]) else 0.001

        # --- Demand zone: swing low area ---
        if i in low_bars:
            # Look back for the last bearish candle before this swing low
            for j in range(i, max(i - 5, 0), -1):
                c = df.iloc[j]
                if float(c["Close"]) < float(c["Open"]):  # bearish candle
                    zone_bottom = float(c["Low"])
                    zone_top    = float(c["Open"])  # base of demand = open of bearish OB
                    if zone_top - zone_bottom < bar_atr * zone_multiplier:
                        zone_top = zone_bottom + bar_atr * zone_multiplier
                    zones.append(Zone(
                        zone_type="demand",
                        bottom=zone_bottom,
                        top=zone_top,
                        formed_at=df.index[j],
                    ))
                    break

        # --- Supply zone: swing high area ---
        if i in high_bars:
            for j in range(i, max(i - 5, 0), -1):
                c = df.iloc[j]
                if float(c["Close"]) > float(c["Open"]):  # bullish candle
                    zone_top    = float(c["High"])
                    zone_bottom = float(c["Open"])
                    if zone_top - zone_bottom < bar_atr * zone_multiplier:
                        zone_bottom = zone_top - bar_atr * zone_multiplier
                    zones.append(Zone(
                        zone_type="supply",
                        bottom=zone_bottom,
                        top=zone_top,
                        formed_at=df.index[j],
                    ))
                    break

    # Mark mitigated zones (price has already traded through them)
    last_close = float(df["Close"].iloc[-1])
    for z in zones:
        if z.zone_type == "demand" and last_close < z.bottom:
            z.mitigated = True
        elif z.zone_type == "supply" and last_close > z.top:
            z.mitigated = True

    return [z for z in zones if not z.mitigated]


# ---------------------------------------------------------------------------
# Fair Value Gaps
# ---------------------------------------------------------------------------

def find_fair_value_gaps(df: pd.DataFrame, min_gap_atr: float = 0.3) -> list[FairValueGap]:
    """
    Detect Fair Value Gaps (3-candle imbalances).
    Bullish FVG: candle[i-2].high < candle[i].low  (gap between bar -2 and bar 0)
    Bearish FVG: candle[i-2].low  > candle[i].high
    """
    fvgs: list[FairValueGap] = []
    atr  = df["ATR14"] if "ATR14" in df.columns else (df["High"] - df["Low"]).rolling(14).mean()
    last_close = float(df["Close"].iloc[-1])

    for i in range(2, len(df)):
        bar_atr = float(atr.iloc[i]) if not pd.isna(atr.iloc[i]) else 0.0
        min_size = bar_atr * min_gap_atr

        h0 = float(df["High"].iloc[i])
        l0 = float(df["Low"].iloc[i])
        h2 = float(df["High"].iloc[i - 2])
        l2 = float(df["Low"].iloc[i - 2])

        # Bullish FVG: gap between low of current bar and high of 2 bars ago
        gap_bottom = h2
        gap_top    = l0
        if gap_top > gap_bottom and (gap_top - gap_bottom) >= min_size:
            filled = last_close <= gap_bottom  # price has come back to fill it
            fvgs.append(FairValueGap(
                gap_type="bullish_fvg",
                top=gap_top, bottom=gap_bottom,
                formed_at=df.index[i],
                filled=filled,
            ))

        # Bearish FVG
        gap_bottom = h0
        gap_top    = l2
        if gap_top > gap_bottom and (gap_top - gap_bottom) >= min_size:
            filled = last_close >= gap_top
            fvgs.append(FairValueGap(
                gap_type="bearish_fvg",
                top=gap_top, bottom=gap_bottom,
                formed_at=df.index[i],
                filled=filled,
            ))

    # Keep only recent unfilled ones (last 50 bars)
    cutoff = df.index[-50] if len(df) >= 50 else df.index[0]
    return [f for f in fvgs if not f.filled and f.formed_at >= cutoff]


# ---------------------------------------------------------------------------
# Change of Character (CHoCH)
# ---------------------------------------------------------------------------

def detect_choch(
    df: pd.DataFrame,
    swing_left:  int = 3,
    swing_right: int = 2,
) -> Optional[str]:
    """
    Detect the most recent Change of Character on LTF.
    CHoCH = first Break of Structure (BOS) opposing the prior trend.
    Returns "bullish_choch" | "bearish_choch" | None
    """
    highs, lows = find_swing_highs_lows(df, swing_left, swing_right)
    if len(highs) < 3 or len(lows) < 3:
        return None

    recent_highs = sorted(highs, key=lambda x: x["time"])[-4:]
    recent_lows  = sorted(lows,  key=lambda x: x["time"])[-4:]
    last_close   = float(df["Close"].iloc[-1])

    # In a downtrend (LH/LL): price breaks above last LH → bullish CHoCH
    prior_trend_down = (recent_highs[-1]["price"] < recent_highs[-2]["price"] and
                        recent_lows[-1]["price"]  < recent_lows[-2]["price"])
    if prior_trend_down and last_close > recent_highs[-1]["price"]:
        return "bullish_choch"

    # In an uptrend (HH/HL): price breaks below last HL → bearish CHoCH
    prior_trend_up = (recent_highs[-1]["price"] > recent_highs[-2]["price"] and
                      recent_lows[-1]["price"]  > recent_lows[-2]["price"])
    if prior_trend_up and last_close < recent_lows[-1]["price"]:
        return "bearish_choch"

    return None


# ---------------------------------------------------------------------------
# Main SMC Signal Engine
# ---------------------------------------------------------------------------

class SMCSignalEngine:
    """
    Multi-timeframe SMC signal generator.

    Usage:
        engine = SMCSignalEngine(mt5_connector, symbol="NAS100")
        signal = engine.scan()
        if signal and signal.is_valid:
            # send to risk manager then execute
    """

    def __init__(
        self,
        mt5,                          # MT5Base instance
        symbol:        str   = "NAS100",
        htf:           str   = "H4",
        mtf:           str   = "H1",
        ltf:           str   = "M15",
        htf_bars:      int   = 200,
        mtf_bars:      int   = 300,
        ltf_bars:      int   = 100,
        min_rr:        float = 3.0,
        zone_touch_pct: float = 0.002,  # price within 0.2% of zone = "touching"
    ):
        self.mt5           = mt5
        self.symbol        = symbol
        self.htf           = htf
        self.mtf           = mtf
        self.ltf           = ltf
        self.htf_bars      = htf_bars
        self.mtf_bars      = mtf_bars
        self.ltf_bars      = ltf_bars
        self.min_rr        = min_rr
        self.zone_touch_pct = zone_touch_pct

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def scan(self) -> Optional[SMCSignal]:
        """
        Full MTF scan. Returns the best signal or None.
        Call this on each new closed bar (e.g. every M15 or H1 candle close).
        """
        # 1. Fetch all three timeframes
        htf_df = add_basic_indicators(
            self.mt5.get_ohlcv(self.symbol, self.htf, self.htf_bars)
        )
        mtf_df = add_basic_indicators(
            self.mt5.get_ohlcv(self.symbol, self.mtf, self.mtf_bars)
        )
        ltf_df = add_basic_indicators(
            self.mt5.get_ohlcv(self.symbol, self.ltf, self.ltf_bars)
        )

        # 2. HTF: determine bias
        htf_highs, htf_lows = find_swing_highs_lows(htf_df, 8, 5)
        htf_bias = classify_market_structure(htf_highs, htf_lows)

        if htf_bias == "neutral":
            return None  # no clear HTF bias → no trade

        # 3. MTF: find unmitigated zones + FVGs
        mtf_zones = find_supply_demand_zones(mtf_df)
        mtf_fvgs  = find_fair_value_gaps(mtf_df)

        # 4. LTF: detect CHoCH
        ltf_choch = detect_choch(ltf_df)

        current_price = float(ltf_df["Close"].iloc[-1])
        current_time  = ltf_df.index[-1]
        atr_ltf       = float(ltf_df["ATR14"].iloc[-1]) if "ATR14" in ltf_df.columns else current_price * 0.001

        # 5. Check for LONG signal
        if htf_bias == "bullish" and ltf_choch == "bullish_choch":
            signal = self._build_long_signal(
                current_price, current_time, atr_ltf,
                mtf_zones, mtf_fvgs, htf_df, htf_bias
            )
            if signal and signal.is_valid:
                return signal

        # 6. Check for SHORT signal
        if htf_bias == "bearish" and ltf_choch == "bearish_choch":
            signal = self._build_short_signal(
                current_price, current_time, atr_ltf,
                mtf_zones, mtf_fvgs, htf_df, htf_bias
            )
            if signal and signal.is_valid:
                return signal

        return None

    # ------------------------------------------------------------------
    # Signal builders
    # ------------------------------------------------------------------

    def _build_long_signal(
        self,
        price, time, atr, zones, fvgs, htf_df, htf_bias
    ) -> Optional[SMCSignal]:

        confluence = ["htf_bullish_bias", "ltf_bullish_choch"]
        best_zone  = None
        best_fvg   = None

        # Find nearest demand zone below current price
        demand_zones = [z for z in zones if z.zone_type == "demand" and z.top < price]
        if demand_zones:
            best_zone = max(demand_zones, key=lambda z: z.top)  # closest to price
            if best_zone.is_near(price, self.zone_touch_pct):
                confluence.append("price_at_demand_zone")

        # Find bullish FVG below current price
        bull_fvgs = [f for f in fvgs if f.gap_type == "bullish_fvg" and f.top < price]
        if bull_fvgs:
            best_fvg = max(bull_fvgs, key=lambda f: f.top)
            confluence.append("bullish_fvg_nearby")

        if not best_zone and not best_fvg:
            return None  # no structure to trade from

        # Entry: current close (market order on next bar)
        entry = price

        # SL: below the demand zone or FVG bottom
        if best_zone:
            sl = best_zone.bottom - atr * 0.5
        elif best_fvg:
            sl = best_fvg.bottom - atr * 0.5
        else:
            sl = entry - atr * 2

        sl_distance = entry - sl
        if sl_distance <= 0:
            return None

        # TP: minimum 1:3 RR, aim for next HTF supply or swing high
        tp_min = entry + sl_distance * self.min_rr
        htf_highs, _ = find_swing_highs_lows(htf_df, 8, 5)
        future_highs = [h for h in htf_highs if h["price"] > entry + sl_distance * 2]
        if future_highs:
            nearest_high = min(future_highs, key=lambda h: h["price"])
            tp = max(tp_min, nearest_high["price"] * 0.998)
            confluence.append("tp_at_htf_swing_high")
        else:
            tp = tp_min

        # Add MACD confirmation
        if "MACD" in htf_df.columns:
            macd_bull = float(htf_df["MACD"].iloc[-1]) > float(htf_df["MACD_signal"].iloc[-1])
            if macd_bull:
                confluence.append("htf_macd_bullish")

        return SMCSignal(
            symbol=self.symbol, direction="buy",
            signal_time=time, entry_price=entry,
            stop_loss=sl, take_profit=tp,
            confluence=confluence, htf_bias=htf_bias,
            zone=best_zone, fvg=best_fvg,
            score=len(confluence),
        )

    def _build_short_signal(
        self,
        price, time, atr, zones, fvgs, htf_df, htf_bias
    ) -> Optional[SMCSignal]:

        confluence = ["htf_bearish_bias", "ltf_bearish_choch"]
        best_zone  = None
        best_fvg   = None

        # Find nearest supply zone above current price
        supply_zones = [z for z in zones if z.zone_type == "supply" and z.bottom > price]
        if supply_zones:
            best_zone = min(supply_zones, key=lambda z: z.bottom)
            if best_zone.is_near(price, self.zone_touch_pct):
                confluence.append("price_at_supply_zone")

        # Find bearish FVG above current price
        bear_fvgs = [f for f in fvgs if f.gap_type == "bearish_fvg" and f.bottom > price]
        if bear_fvgs:
            best_fvg = min(bear_fvgs, key=lambda f: f.bottom)
            confluence.append("bearish_fvg_nearby")

        if not best_zone and not best_fvg:
            return None

        entry = price

        if best_zone:
            sl = best_zone.top + atr * 0.5
        elif best_fvg:
            sl = best_fvg.top + atr * 0.5
        else:
            sl = entry + atr * 2

        sl_distance = sl - entry
        if sl_distance <= 0:
            return None

        tp_min = entry - sl_distance * self.min_rr
        _, htf_lows = find_swing_highs_lows(htf_df, 8, 5)
        future_lows = [l for l in htf_lows if l["price"] < entry - sl_distance * 2]
        if future_lows:
            nearest_low = max(future_lows, key=lambda l: l["price"])
            tp = min(tp_min, nearest_low["price"] * 1.002)
            confluence.append("tp_at_htf_swing_low")
        else:
            tp = tp_min

        if "MACD" in htf_df.columns:
            macd_bear = float(htf_df["MACD"].iloc[-1]) < float(htf_df["MACD_signal"].iloc[-1])
            if macd_bear:
                confluence.append("htf_macd_bearish")

        return SMCSignal(
            symbol=self.symbol, direction="sell",
            signal_time=time, entry_price=entry,
            stop_loss=sl, take_profit=tp,
            confluence=confluence, htf_bias=htf_bias,
            zone=best_zone, fvg=best_fvg,
            score=len(confluence),
        )
