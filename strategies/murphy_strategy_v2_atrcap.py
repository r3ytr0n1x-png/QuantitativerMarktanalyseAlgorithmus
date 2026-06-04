"""
Murphy-Strategie V2 — basierend auf "Technical Analysis of the Financial Markets"
==================================================================================
Verbesserungen gegenüber V1:

1. RSI Failure Swing (Murphy p.242) — neu implementiert:
   V1-Problem: Window-basierte Suche fand falsche Muster weil alle
               RSI-Werte unter 30 als "Tröge" gezählt wurden.
   V2-Fix:     Echte Peak/Trough-Erkennung. Sucht explizit die Sequenz:
               Trough1 (unter oversold) → Peak → Trough2 > Trough1 → Break Peak

2. RSI Divergenz (Murphy p.244) — echte Divergenz:
   V1-Problem: "Preis im unteren Quartil" ist KEINE Divergenz-Prüfung.
   V2-Fix:     Vergleicht zwei lokale Preistiefs mit ihren RSI-Werten
               zum selben Zeitpunkt (klassische Definition).

3. Stochastic — Zone präziser:
   V1: Crossover unter stoch_low + 10
   V2: Crossover unter stoch_low + 5 — weniger False Positives

4. FESTE Parameter (nicht mehr optimiert):
   RSI oversold/overbought: 35 / 65
   Lookback: 20 Tage (1 Monat Daily)
   Cooldown: 3 Tage
   Min Signals: 2 von 4 (Failure Swing zählt 2, da stärkstes Signal)

5. SL / TP eingebaut (neu in V2):
   SL  = 1.5x ATR vom Entry (passt sich Volatilität an)
   TP  = 2.5x SL-Distanz   (RRR 2.5 — profitabel ab ~29% WR)
   Trailing: aktiviert bei 1x SL-Distanz Profit, folgt mit 1x ATR
   → kein fixer Exit mehr über RSI/Momentum allein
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
    k_period: int = 14, d_period: int = 3,
) -> tuple[pd.Series, pd.Series]:
    """Slow Stochastic %K und %D (Murphy p.250)."""
    lowest_low   = low.rolling(k_period).min()
    highest_high = high.rolling(k_period).max()
    range_hl     = highest_high - lowest_low
    k_fast = 100 * (close - lowest_low) / range_hl.replace(0, np.nan)
    k_slow = k_fast.rolling(d_period).mean()
    d_slow = k_slow.rolling(d_period).mean()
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
        (l - c.shift()).abs(),
    ], axis=1).max(axis=1).rolling(14).mean()

    return df


# ---------------------------------------------------------------------------
# V2: Robuste Peak/Trough Erkennung
# ---------------------------------------------------------------------------

def _find_local_extrema(series: np.ndarray, min_distance: int = 2) -> tuple[list, list]:
    """
    Findet lokale Tiefs (troughs) und Hochs (peaks).
    min_distance: Mindestabstand zwischen zwei Extrema in Bars.
    Returns: (trough_indices, peak_indices)
    """
    n = len(series)
    troughs, peaks = [], []

    for i in range(1, n - 1):
        if series[i] < series[i - 1] and series[i] < series[i + 1]:
            if not troughs or (i - troughs[-1]) >= min_distance:
                troughs.append(i)
        if series[i] > series[i - 1] and series[i] > series[i + 1]:
            if not peaks or (i - peaks[-1]) >= min_distance:
                peaks.append(i)

    return troughs, peaks


# ---------------------------------------------------------------------------
# V2: RSI Failure Swing — echte Implementierung (Murphy p.242)
# ---------------------------------------------------------------------------

def detect_rsi_failure_swing_v2(
    rsi: pd.Series,
    i: int,
    lookback: int = 20,
    oversold: float = 35.0,
    overbought: float = 65.0,
) -> str | None:
    """
    Bullish Failure Swing (korrekte Sequenz):
      1. Trough1: RSI fällt UNTER oversold
      2. Peak:    RSI erholt sich über oversold
      3. Trough2: RSI fällt zurück aber NICHT unter Trough1 (higher low)
      4. Break:   Aktueller RSI bricht über Peak → BUY Signal

    Bearish Failure Swing (umgekehrt):
      1. Peak1:   RSI steigt ÜBER overbought
      2. Trough:  RSI fällt unter overbought
      3. Peak2:   RSI steigt aber NICHT über Peak1 (lower high)
      4. Break:   Aktueller RSI bricht unter Trough → SELL Signal
    """
    if i < lookback + 3:
        return None

    window_arr = rsi.iloc[i - lookback: i + 1].values
    troughs, peaks = _find_local_extrema(window_arr, min_distance=2)
    current_rsi = window_arr[-1]

    # ── Bullish Failure Swing ──────────────────────────────────────────
    bull_troughs = [t for t in troughs if window_arr[t] < oversold]
    for t1_idx in bull_troughs:
        mid_peaks = [p for p in peaks if p > t1_idx and window_arr[p] > oversold]
        if not mid_peaks:
            continue
        peak_idx = mid_peaks[0]
        peak_val = window_arr[peak_idx]

        later_troughs = [t for t in troughs if t > peak_idx]
        if not later_troughs:
            continue
        t2_idx = later_troughs[0]

        # Higher low + Break über Peak
        if window_arr[t2_idx] > window_arr[t1_idx] and current_rsi > peak_val:
            return "bullish"

    # ── Bearish Failure Swing ──────────────────────────────────────────
    bear_peaks = [p for p in peaks if window_arr[p] > overbought]
    for p1_idx in bear_peaks:
        mid_troughs = [t for t in troughs if t > p1_idx and window_arr[t] < overbought]
        if not mid_troughs:
            continue
        trough_idx = mid_troughs[0]
        trough_val = window_arr[trough_idx]

        later_peaks = [p for p in peaks if p > trough_idx]
        if not later_peaks:
            continue
        p2_idx = later_peaks[0]

        # Lower high + Break unter Trough
        if window_arr[p2_idx] < window_arr[p1_idx] and current_rsi < trough_val:
            return "bearish"

    return None


# ---------------------------------------------------------------------------
# V2: Echte RSI Divergenz (Murphy p.244)
# ---------------------------------------------------------------------------

def detect_rsi_divergence_v2(
    close: pd.Series,
    rsi: pd.Series,
    i: int,
    lookback: int = 20,
) -> str | None:
    """
    Echte Divergenz: Vergleicht zwei lokale Extrema direkt.

    Bullish:
      Preis Tief2 < Preis Tief1 (tieferes Preistief)
      RSI   Tief2 > RSI   Tief1 (höheres RSI-Tief)
      → Verkäufer verlieren Kraft

    Bearish:
      Preis Hoch2 > Preis Hoch1 (höheres Preishoch)
      RSI   Hoch2 < RSI   Hoch1 (niedrigeres RSI-Hoch)
      → Käufer verlieren Kraft
    """
    if i < lookback + 5:
        return None

    price_arr = close.iloc[i - lookback: i + 1].values
    rsi_arr   = rsi.iloc[i - lookback: i + 1].values
    n = len(price_arr)

    price_troughs, price_peaks = _find_local_extrema(price_arr, min_distance=3)

    # ── Bullish Divergenz ──────────────────────────────────────────────
    if len(price_troughs) >= 2:
        t1, t2 = price_troughs[-2], price_troughs[-1]
        price_lower  = price_arr[t2] < price_arr[t1]   # tieferes Preistief
        rsi_higher   = rsi_arr[t2]   > rsi_arr[t1]     # höheres RSI-Tief
        rsi_low_zone = rsi_arr[t2] < 45                # noch unterdrückt
        t2_recent    = (n - 1 - t2) <= 3               # max 3 Bars zurück

        if price_lower and rsi_higher and rsi_low_zone and t2_recent:
            return "bullish"

    # ── Bearish Divergenz ─────────────────────────────────────────────
    if len(price_peaks) >= 2:
        p1, p2 = price_peaks[-2], price_peaks[-1]
        price_higher  = price_arr[p2] > price_arr[p1]  # höheres Preishoch
        rsi_lower     = rsi_arr[p2]   < rsi_arr[p1]    # niedrigeres RSI-Hoch
        rsi_high_zone = rsi_arr[p2] > 55               # noch erhöht
        p2_recent     = (n - 1 - p2) <= 3

        if price_higher and rsi_lower and rsi_high_zone and p2_recent:
            return "bearish"

    return None


# ---------------------------------------------------------------------------
# V2 Hauptstrategie
# ---------------------------------------------------------------------------

class MurphyStrategyV2AtrCap(BaseStrategy):
    """
    Murphy Confluence V2 ATR-Cap — wie V2 aber mit ATR_CAP=25 USD.
    Verhindert unrealistische SL/TP bei extremer Volatilität (z.B. Corona, Zölle).

    FESTE PARAMETER:
      RSI_OVERSOLD   = 35   (GLD Daily: 30 zu selten)
      RSI_OVERBOUGHT = 65
      STOCH_LOW      = 25
      STOCH_HIGH     = 75
      LOOKBACK       = 20   (1 Monat Daily)
      COOLDOWN       = 3    (Tage Pause)
      MIN_SIGNALS    = 2    (von max. 4)

    Score-System:
      Failure Swing: +2  (Murphy's stärkstes Signal — zählt doppelt)
      RSI Divergenz: +1
      Stochastic:    +1
      → Trade bei Score >= 2 + SMA200 Trend-Filter
    """

    RSI_OVERSOLD   = 35.0
    RSI_OVERBOUGHT = 65.0
    STOCH_LOW      = 25.0
    STOCH_HIGH     = 75.0
    LOOKBACK       = 20
    COOLDOWN       = 3
    MIN_SIGNALS    = 2

    # ── SL / TP Parameter (Gold Daily spezifisch) ─────────────────────
    # Gold ATR Daily ≈ 15–25 USD. Bei SL_ATR_MULT=1.5 und RRR=2.5:
    #   SL  ≈ 22–37 USD  (realistisch für Daily-Swing)
    #   TP  ≈ 55–92 USD  (entspricht 2–4 Tage Move)
    # Trailing aktiviert wenn Preis 1x SL-Distanz im Profit ist.
    ATR_CAP        = 25.0  # ATR Cap: verhindert absurde SL/TP bei hoher Volatilität
    SL_ATR_MULT    = 1.5   # Stop Loss         = 1.5x ATR vom Entry
    TP1_RRR        = 2.0   # Take Profit 1     = 2.0x SL → 75% schließen (früher sichern)
    TP2_RRR        = 4.0   # Take Profit 2     = 4.0x SL → 25% laufen lassen (großer Move)
    TP1_CLOSE_PCT  = 0.75  # 75% der Position bei TP1 schließen
    TRAIL_ATR_MULT = 1.0   # Trailing Stop (nach TP1) = 1.0x ATR hinter Kurs

    def __init__(self):
        self._last_bar   = -999
        self._position   = 0
        self._sl         = 0.0   # Hard Stop Loss Preis
        self._tp1        = 0.0   # Take Profit 1 (2.0x RRR) → 75% schließen
        self._tp2        = 0.0   # Take Profit 2 (4.0x RRR) → 25% laufen lassen
        self._sl_dist    = 0.0   # SL-Distanz in USD
        self._tp1_hit    = False # TP1 bereits getroffen?
        self._trail_stop = 0.0   # Trailing Stop (aktiv nach TP1)

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.COOLDOWN:
            return "flat"

        needed = ["rsi14", "stoch_k", "stoch_d", "sma200", "atr14", "momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row      = df.iloc[i]
        close    = float(row["Close"])
        rsi      = float(row["rsi14"])
        stk      = float(row["stoch_k"])
        std_d    = float(row["stoch_d"])
        sma200   = float(row["sma200"])
        atr_raw  = float(row["atr14"])
        atr      = min(atr_raw, self.ATR_CAP)  # ATR gecapped
        mom      = float(row["momentum10"])
        mom_prev = float(df["momentum10"].iloc[i - 1]) if i > 0 else 0.0
        prev_stk = float(df["stoch_k"].iloc[i - 1]) if i > 0 else stk
        prev_std = float(df["stoch_d"].iloc[i - 1]) if i > 0 else std_d

        in_uptrend   = close > sma200
        in_downtrend = close < sma200

        # ── Signale ───────────────────────────────────────────────────
        failure    = detect_rsi_failure_swing_v2(
            df["rsi14"], i, self.LOOKBACK,
            self.RSI_OVERSOLD, self.RSI_OVERBOUGHT,
        )
        divergence = detect_rsi_divergence_v2(
            df["Close"], df["rsi14"], i, self.LOOKBACK,
        )

        stoch_bull = (stk > std_d) and (prev_stk <= prev_std) and (stk < self.STOCH_LOW + 5)
        stoch_bear = (stk < std_d) and (prev_stk >= prev_std) and (stk > self.STOCH_HIGH - 5)

        # ── LONG Entry ───────────────────────────────────────────────
        if self._position == 0:
            long_score = 0
            if failure    == "bullish": long_score += 2
            if divergence == "bullish": long_score += 1
            if stoch_bull:              long_score += 1

            if long_score >= self.MIN_SIGNALS and in_uptrend:
                sl_dist          = self.SL_ATR_MULT * atr
                self._position   = 1
                self._last_bar   = i
                self._sl_dist    = sl_dist
                self._sl         = close - sl_dist
                self._tp1        = close + self.TP1_RRR * sl_dist
                self._tp2        = close + self.TP2_RRR * sl_dist
                self._tp1_hit    = False
                self._trail_stop = self._sl
                return "buy"

            # ── SHORT Entry ────────────────────────────────────────────
            short_score = 0
            if failure    == "bearish": short_score += 2
            if divergence == "bearish": short_score += 1
            if stoch_bear:              short_score += 1

            if short_score >= self.MIN_SIGNALS and in_downtrend:
                sl_dist          = self.SL_ATR_MULT * atr
                self._position   = -1
                self._last_bar   = i
                self._sl_dist    = sl_dist
                self._sl         = close + sl_dist
                self._tp1        = close - self.TP1_RRR * sl_dist
                self._tp2        = close - self.TP2_RRR * sl_dist
                self._tp1_hit    = False
                self._trail_stop = self._sl
                return "sell"

        # ── EXIT Long ────────────────────────────────────────────────
        if self._position == 1:

            # Hard SL getroffen → voller Verlust (nur wenn TP1 noch nicht hit)
            if close <= self._sl:
                self._position = 0
                self._tp1_hit  = False
                return "flat"

            # TP1 getroffen → 75% schließen, SL auf Entry ziehen
            if not self._tp1_hit and close >= self._tp1:
                self._tp1_hit    = True
                entry_approx     = self._sl + self._sl_dist
                self._sl         = entry_approx      # SL → Break-Even
                self._trail_stop = entry_approx      # Trail startet bei Entry
                # Engine unterstützt kein partial_close →
                # Wir schliessen die komplette Position bei TP1.
                # Effekt: 100% zum TP1-Preis gesichert (besser als 75%).
                # Der Trailing-Rest (25%) entfällt damit, was konservativ ist.
                # Für echtes Partial-Close: Engine-Erweiterung nötig.
                self._position = 0
                self._tp1_hit  = False
                return "flat"

            # Nach TP1: Trailing Stop auf restliche 25%
            if self._tp1_hit:
                new_trail = close - self.TRAIL_ATR_MULT * atr
                self._trail_stop = max(self._trail_stop, new_trail)

                # TP2 erreicht → restliche 25% schließen
                if close >= self._tp2:
                    self._position = 0
                    self._tp1_hit  = False
                    return "flat"

                # Trailing Stop getroffen → restliche 25% schließen
                if close < self._trail_stop:
                    self._position = 0
                    self._tp1_hit  = False
                    return "flat"

        # ── EXIT Short ───────────────────────────────────────────────
        if self._position == -1:

            # Hard SL getroffen
            if close >= self._sl:
                self._position = 0
                self._tp1_hit  = False
                return "flat"

            # TP1 getroffen → 75% schließen, SL auf Entry
            if not self._tp1_hit and close <= self._tp1:
                self._tp1_hit    = True
                entry_approx     = self._sl - self._sl_dist
                self._sl         = entry_approx
                self._trail_stop = entry_approx
            # Nach TP1: Trailing auf restliche 25% (nur wenn Engine partial unterstützt)
            if self._tp1_hit:
                new_trail = close + self.TRAIL_ATR_MULT * atr
                self._trail_stop = min(self._trail_stop, new_trail)

                if close <= self._tp2:
                    self._position = 0
                    self._tp1_hit  = False
                    return "flat"

                if close > self._trail_stop:
                    self._position = 0
                    self._tp1_hit  = False
                    return "flat"

        return "flat"


# ---------------------------------------------------------------------------
# V2 für 1H Timeframe — mit Session-Filter (basierend auf Datenanalyse)
# ---------------------------------------------------------------------------

class MurphyStrategyV2_1H_AtrCap(MurphyStrategyV2AtrCap):
    """
    Murphy V2 optimiert für XAUUSD 1H.

    Session-Analyse Erkenntnisse (2019–2026, 43k Bars):
      BESTE Stunden (UTC):  07, 08, 21, 22, 23
        - 07: Frankfurt Open  WR=51.2% edge=+0.025
        - 08: London Open     WR=54.1% edge=+0.017  ← höchste WR
        - 21–23: Asia Early   WR=52–56% edge=+0.11  ← stärkster Edge
      MEIDEN (UTC): 13, 14, 15
        - 13: NYSE Open       avg=-0.002% edge=-0.006
        - 15: schlimmste St.  avg=-0.005% edge=-0.017

    Parameter-Anpassungen für 1H vs Daily:
      LOOKBACK       = 50   (50 Stunden ≈ 1 Woche)
      COOLDOWN       = 6    (6 Stunden Pause)
      SL_ATR_MULT    = 1.5  (gleich)
      TP_RRR         = 2.5  (gleich)
      TRAIL_TRIGGER  = 1.0  (gleich)
    """

    # 1H spezifische Overrides
    LOOKBACK       = 50
    COOLDOWN       = 6

    # Session-Filter (UTC Stunden)
    # Basierend auf Analyse: beste Entry-Fenster
    ALLOWED_HOURS  = {7, 8, 9, 21, 22, 23}   # Frankfurt + London + Asia Early
    BLOCKED_HOURS  = {13, 14, 15}             # NYSE Open — Gold wird gedrückt
    USE_SESSION_FILTER = True

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        # Session-Filter: Entry nur in erlaubten Stunden
        if self.USE_SESSION_FILTER and "hour" in df.columns:
            hour = int(df["hour"].iloc[i])
            if hour in self.BLOCKED_HOURS:
                return "flat"
            # Für Entries (nicht Exits): nur in ALLOWED_HOURS
            if self._position == 0 and hour not in self.ALLOWED_HOURS:
                return "flat"

        return super().generate_signal(df, i)


def add_session_column(df: pd.DataFrame) -> pd.DataFrame:
    """Fügt hour-Spalte für Session-Filter hinzu."""
    df = df.copy()
    if hasattr(df.index, "hour"):
        df["hour"] = df.index.hour
    return df
