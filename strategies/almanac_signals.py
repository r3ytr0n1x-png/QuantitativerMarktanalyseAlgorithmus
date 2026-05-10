"""
Almanac Seasonal Signals — based on Stock Trader's Almanac 2026 (Hirsch)

Key strategies encoded:
  1. Best Six Months (Nov–Apr) / Worst Six Months (May–Oct)
  2. MACD-Timing overlay for Best Six Months entries/exits
  3. January Barometer + First Five Days indicator
  4. Super-8 Days (intramonth bullish bias)
  5. Santa Claus Rally (last 5 + first 2 trading days of year)
  6. Sector Seasonality calendar
"""

from datetime import date, timedelta
import pandas as pd
import numpy as np
from typing import Optional


# ---------------------------------------------------------------------------
# 1. Best Six Months  (Almanac p.54 / p.56)
# ---------------------------------------------------------------------------

BEST_SIX_MONTHS = {11, 12, 1, 2, 3, 4}    # November–April  (75-yr avg +7.2% DJIA)
WORST_SIX_MONTHS = {5, 6, 7, 8, 9, 10}    # May–October     (75-yr avg +0.9% DJIA)


def is_best_six_months(dt: date) -> bool:
    """Return True if date falls in the seasonally favourable Nov–Apr window."""
    return dt.month in BEST_SIX_MONTHS


def best_six_months_signal(df: pd.DataFrame) -> pd.Series:
    """
    Binary signal (1 = Best Six Months, 0 = Worst Six Months).
    df must have a DatetimeIndex.
    """
    return df.index.month.isin(BEST_SIX_MONTHS).astype(int)


# ---------------------------------------------------------------------------
# 2. MACD-Timing for Best Six Months  (Almanac p.56 — triples results)
# ---------------------------------------------------------------------------

def macd_best_six_months_signal(
    df: pd.DataFrame,
    close_col: str = "Close",
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.Series:
    """
    Almanac MACD-timing overlay on the Best Six Months strategy.

    Rules (from Almanac p.56):
      - Starting Oct 1: look for first MACD bullish crossover → BUY
      - Starting Apr 1: look for first MACD bearish crossover  → SELL
      - Outside the seasonal window: no new longs

    Returns: Series of {1 = long, 0 = flat} aligned to df.index.
    """
    close = df[close_col].copy()

    # MACD components
    ema_fast   = close.ewm(span=fast,   adjust=False).mean()
    ema_slow   = close.ewm(span=slow,   adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()

    macd_bull  = (macd_line > signal_line)       # True on bullish crossover area
    macd_cross_up   = macd_bull & ~macd_bull.shift(1).fillna(False)
    macd_cross_down = ~macd_bull & macd_bull.shift(1).fillna(True)

    position = pd.Series(0, index=df.index)
    in_trade = False

    for i, idx in enumerate(df.index):
        month = idx.month

        if not in_trade:
            # BUY window: Oct 1 → end of Oct (get in before Nov if MACD confirms)
            if month == 10 and macd_cross_up.iloc[i]:
                in_trade = True
            # Fallback: enter Nov 1 even without crossover if trend is up
            elif month == 11 and not in_trade:
                if macd_line.iloc[i] > signal_line.iloc[i]:
                    in_trade = True
        else:
            # SELL window: from Apr 1 onward
            if month >= 4 and macd_cross_down.iloc[i]:
                in_trade = False
            # Hard exit: May 31 regardless
            elif month == 5 and idx.day >= 28:
                in_trade = False

        position.iloc[i] = 1 if in_trade else 0

    return position


# ---------------------------------------------------------------------------
# 3. January Indicators  (Almanac p.10–20)
# ---------------------------------------------------------------------------

def january_first_five_days(df: pd.DataFrame, year: int, close_col: str = "Close") -> Optional[float]:
    """
    Return % change of S&P (or any index) over the first 5 trading days of January.
    Positive → bullish signal for full year (83.3% accuracy for up years per Almanac).
    """
    jan_data = df[
        (df.index.year == year) & (df.index.month == 1)
    ][close_col].head(5)

    if len(jan_data) < 5:
        return None

    return (jan_data.iloc[-1] / jan_data.iloc[0] - 1) * 100


def january_barometer(df: pd.DataFrame, year: int, close_col: str = "Close") -> Optional[float]:
    """
    January Barometer (Hirsch 1972): full-month January % change.
    'As January goes, so goes the year' — only 12 errors in 75 years.
    """
    jan = df[(df.index.year == year) & (df.index.month == 1)][close_col]
    if len(jan) < 5:
        return None
    return (jan.iloc[-1] / jan.iloc[0] - 1) * 100


def january_trifecta(df: pd.DataFrame, year: int, close_col: str = "Close") -> dict:
    """
    January Trifecta (Almanac p.20):
      1. Santa Claus Rally (last 5 + first 2 trading days of year)  positive?
      2. First Five Days positive?
      3. Full January positive?
    All three positive → very strong full-year signal.
    """
    ffdays = january_first_five_days(df, year, close_col)
    jan_bar = january_barometer(df, year, close_col)

    # Santa Claus Rally: last 5 trading days of prev year + first 2 of new year
    prev_year_end = df[(df.index.year == year - 1)][close_col].tail(5)
    new_year_start = df[(df.index.year == year) & (df.index.month == 1)][close_col].head(2)

    scr_change = None
    if len(prev_year_end) >= 1 and len(new_year_start) >= 2:
        scr_change = (new_year_start.iloc[-1] / prev_year_end.iloc[0] - 1) * 100

    all_positive = (
        scr_change is not None and scr_change > 0 and
        ffdays is not None and ffdays > 0 and
        jan_bar is not None and jan_bar > 0
    )

    return {
        "santa_claus_rally_pct":  round(scr_change, 2) if scr_change else None,
        "first_five_days_pct":    round(ffdays, 2) if ffdays else None,
        "january_barometer_pct":  round(jan_bar, 2) if jan_bar else None,
        "trifecta_bullish":       all_positive,
    }


# ---------------------------------------------------------------------------
# 4. Super-8 Days  (Almanac p.76 — intramonth bullish bias)
# ---------------------------------------------------------------------------

def get_super8_days(df: pd.DataFrame) -> pd.Series:
    """
    Mark the 'Super-8' trading days per month:
      - Last 3 trading days of the previous month  (days -3, -2, -1)
      - First 2 trading days of the current month  (days +1, +2)
      - Middle 3 trading days (days 9, 10, 11 of the month)

    Returns a boolean Series: True on Super-8 days.
    Per Almanac p.76: these 8 days generate more gains than all 13 remaining days combined.
    """
    is_super8 = pd.Series(False, index=df.index)

    trading_days_by_month = {}
    for idx in df.index:
        key = (idx.year, idx.month)
        trading_days_by_month.setdefault(key, []).append(idx)

    all_months = sorted(trading_days_by_month.keys())

    for i, key in enumerate(all_months):
        days = trading_days_by_month[key]
        n = len(days)

        # First 2 trading days of month
        for d in days[:2]:
            is_super8[d] = True

        # Middle 3 (index 8, 9, 10 = trading day 9, 10, 11)
        for d in days[8:11]:
            is_super8[d] = True

        # Last 3 trading days of month (will be "last 3 of prev month" for next month)
        if i + 1 < len(all_months):
            for d in days[-3:]:
                is_super8[d] = True

    return is_super8


# ---------------------------------------------------------------------------
# 5. Santa Claus Rally  (Almanac p.130)
# ---------------------------------------------------------------------------

def santa_claus_rally_window(df: pd.DataFrame) -> pd.Series:
    """
    Mark the Santa Claus Rally window: last 5 trading days of year + first 2 of new year.
    Historically: S&P up in ~79% of these windows.
    'If Santa Claus should fail to call, bears may come to Broad and Wall.'
    """
    is_scr = pd.Series(False, index=df.index)

    for year in df.index.year.unique():
        year_data    = df[df.index.year == year]
        next_data    = df[df.index.year == year + 1]

        # Last 5 trading days of current year
        for d in year_data.index[-5:]:
            is_scr[d] = True

        # First 2 trading days of next year
        if len(next_data) >= 2:
            for d in next_data.index[:2]:
                is_scr[d] = True

    return is_scr


# ---------------------------------------------------------------------------
# 6. Sector Seasonality  (Almanac p.94-98)
# ---------------------------------------------------------------------------

# From the Sector Index Seasonality Table (25-yr avg returns)
SECTOR_SEASONALITY = {
    # (start_month, end_month): (ticker_hint, direction, avg_25yr_return_pct)
    "nat_gas_long":       {"start": 3,  "end": 6,  "dir": "long",  "avg_pct": 16.19, "etf": "UNG"},
    "infotech_long_mar":  {"start": 3,  "end": 7,  "dir": "long",  "avg_pct": 10.87, "etf": "XLK"},
    "utilities_long":     {"start": 3,  "end": 10, "dir": "long",  "avg_pct":  9.32, "etf": "XLU"},
    "computer_long_apr":  {"start": 4,  "end": 7,  "dir": "long",  "avg_pct":  9.24, "etf": "XLK"},
    "banking_short_may":  {"start": 5,  "end": 7,  "dir": "short", "avg_pct": -6.30, "etf": "KBE"},
    "gold_short_may":     {"start": 5,  "end": 6,  "dir": "short", "avg_pct": -6.83, "etf": "GLD"},
    "oil_short_jun":      {"start": 6,  "end": 8,  "dir": "short", "avg_pct": -5.67, "etf": "XLE"},
    "gold_long_jul":      {"start": 7,  "end": 12, "dir": "long",  "avg_pct":  8.18, "etf": "GLD"},
    "biotech_long_aug":   {"start": 8,  "end": 3,  "dir": "long",  "avg_pct": 11.18, "etf": "XBI"},
    "infotech_long_aug":  {"start": 8,  "end": 1,  "dir": "long",  "avg_pct":  9.67, "etf": "XLK"},
    "semis_short_aug":    {"start": 8,  "end": 10, "dir": "short", "avg_pct": -7.69, "etf": "SOXX"},
    "banking_long_oct":   {"start": 10, "end": 5,  "dir": "long",  "avg_pct": 11.95, "etf": "KBE"},
    "computer_short_jan": {"start": 1,  "end": 3,  "dir": "short", "avg_pct": -5.13, "etf": "XLK"},
}


def get_active_sector_plays(dt: date) -> list[dict]:
    """Return all active sector seasonality plays for a given date."""
    active = []
    for name, play in SECTOR_SEASONALITY.items():
        start, end = play["start"], play["end"]
        m = dt.month
        if start <= end:
            in_window = start <= m <= end
        else:  # wraps year-end (e.g. Aug→Jan)
            in_window = m >= start or m <= end

        if in_window:
            active.append({"name": name, **play})

    return active


# ---------------------------------------------------------------------------
# 7. Combined Almanac Bias Score  (composite of all signals)
# ---------------------------------------------------------------------------

def almanac_bias_score(
    df: pd.DataFrame,
    dt: date,
    close_col: str = "Close",
    year: Optional[int] = None,
) -> dict:
    """
    Composite almanac bias for a given date.
    Returns a dict with individual signals and a total score (-3 to +5).

    Score guide:
      >= +3  → strong seasonal tailwind — increase position size
        +1   → mild tailwind
         0   → neutral
        -1   → mild headwind — reduce size
      <= -2  → strong headwind — stay flat or reduce aggressively
    """
    if year is None:
        year = dt.year

    score = 0
    signals = {}

    # 1. Best Six Months
    b6m = is_best_six_months(dt)
    signals["best_six_months"] = b6m
    score += 1 if b6m else -1

    # 2. Super-8 day
    super8 = get_super8_days(df)
    is_s8 = super8.get(pd.Timestamp(dt), False)
    signals["super8_day"] = bool(is_s8)
    score += 1 if is_s8 else 0

    # 3. Santa Claus Rally window
    scr = santa_claus_rally_window(df)
    is_scr = scr.get(pd.Timestamp(dt), False)
    signals["santa_claus_rally"] = bool(is_scr)
    score += 1 if is_scr else 0

    # 4. January Trifecta (available after Jan)
    if dt.month > 1:
        trifecta = january_trifecta(df, year, close_col)
        signals["january_trifecta"] = trifecta["trifecta_bullish"]
        score += 2 if trifecta["trifecta_bullish"] else 0
    else:
        signals["january_trifecta"] = None

    # 5. Active sector plays
    active_sectors = get_active_sector_plays(dt)
    signals["active_sector_plays"] = [p["name"] for p in active_sectors]

    signals["total_score"] = score
    signals["date"] = dt.isoformat()

    return signals
