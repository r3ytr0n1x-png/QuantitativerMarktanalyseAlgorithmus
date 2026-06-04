"""
Regime-basiertes Trading System
================================
Regime 1: Trend (ADX > 25, VIX < 20)     -> Murphy Trend Strategie
Regime 2: Range (ADX < 20, VIX 15-25)    -> Mean Reversion (Z-Score + RSI2)
Regime 3: Crash (VIX > 30)               -> Kein Trading
Regime 4: Erholung (VIX faellt von >25)  -> Aggressive Longs
"""

import sys
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators, compute_adx
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig, Trade
from risk.ftmo_guard import FTMOConfig, FTMOViolationError


# ---------------------------------------------------------------------------
# Regime Erkennung
# ---------------------------------------------------------------------------

def load_vix(start="2021-01-01") -> pd.Series:
    """Laedt VIX Daily Daten und interpoliert auf 15min."""
    vix = yf.download("^VIX", start=start, progress=False, multi_level_index=False)
    vix.index = pd.to_datetime(vix.index)
    return vix["Close"].rename("vix")


def add_regime(df: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    """
    Fuegt Regime-Spalte zum DataFrame hinzu.
    0 = Crash (kein Trading)
    1 = Trend (Murphy Trend)
    2 = Range (Mean Reversion)
    3 = Erholung (aggressiv Long)
    """
    df = df.copy()

    # VIX auf 15min interpolieren (forward fill)
    vix_15m = vix.reindex(df.index, method="ffill")
    df["vix"] = vix_15m

    # ADX berechnen falls nicht vorhanden
    if "adx" not in df.columns:
        df["adx"] = compute_adx(df, 14)

    # VIX 20-Tage Durchschnitt fuer Trend-Erkennung
    df["vix_ma20"] = df["vix"].rolling(20).mean()
    df["vix_falling"] = df["vix"] < df["vix_ma20"]

    def classify(row):
        vix_val = row.get("vix", 20)
        adx_val = row.get("adx", 15)

        if pd.isna(vix_val) or pd.isna(adx_val):
            return 2  # Default: Range

        if vix_val > 30:
            return 0  # Crash

        if vix_val > 25 and row.get("vix_falling", False):
            return 3  # Erholung

        if adx_val > 25 and vix_val < 22:
            return 1  # Trend

        return 2  # Range

    df["regime"] = df.apply(classify, axis=1)
    return df


# ---------------------------------------------------------------------------
# Regime-basierte Strategie
# ---------------------------------------------------------------------------

class RegimeStrategy(BaseStrategy):
    """
    Aktiviert automatisch die passende Sub-Strategie je nach Markt-Regime.
    """

    def __init__(
        self,
        # Murphy Trend Parameter
        rsi_entry_cross: float = 50.0,
        stoch_max_entry: float = 60.0,
        # Mean Reversion Parameter
        zscore_threshold: float = 1.5,
        rsi2_long:        float = 20.0,
        rsi2_short:       float = 80.0,
        # Gemeinsam
        cooldown: int = 5,
    ):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.zscore_threshold = zscore_threshold
        self.rsi2_long        = rsi2_long
        self.rsi2_short       = rsi2_short
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"

        row    = df.iloc[i]
        regime = int(row.get("regime", 2))

        # Regime 0: Crash — kein Trading
        if regime == 0:
            return "flat"

        # Regime 1: Trend — Murphy Trend Strategie
        if regime == 1:
            return self._murphy_signal(df, i)

        # Regime 2: Range — Mean Reversion
        if regime == 2:
            return self._mean_reversion_signal(df, i)

        # Regime 3: Erholung — aggressiv Long
        if regime == 3:
            return self._recovery_signal(df, i)

        return "flat"

    def _murphy_signal(self, df: pd.DataFrame, i: int) -> str:
        """Murphy Trend: RSI Cross + Stochastic + SMA200 Trend."""
        needed = ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        rsi_p = float(prev["rsi14"])
        stk   = float(row["stoch_k"])
        std_  = float(row["stoch_d"])
        stk_p = float(prev["stoch_k"])
        std_p = float(prev["stoch_d"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])
        mom    = float(row["momentum10"])
        mom_p  = float(prev["momentum10"])

        trend_up   = close > sma50 > sma200
        trend_down = close < sma50 < sma200

        rsi_recovery  = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rejection = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull    = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear    = (stk < std_) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_bull      = mom > 0 and mom > mom_p
        mom_bear      = mom < 0 and mom < mom_p

        if trend_up and (rsi_recovery or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rejection or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"

        return "flat"

    def _mean_reversion_signal(self, df: pd.DataFrame, i: int) -> str:
        """Mean Reversion: Z-Score + RSI2 im Range-Markt."""
        needed = ["zscore_20", "rsi2", "sma200", "bb_upper", "bb_lower"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row    = df.iloc[i]
        close  = float(row["Close"])
        z      = float(row["zscore_20"])
        rsi2   = float(row["rsi2"])
        sma200 = float(row["sma200"])
        bb_up  = float(row["bb_upper"])
        bb_lo  = float(row["bb_lower"])

        # Long: Z-Score tief + RSI2 überverkauft + über SMA200
        if (z < -self.zscore_threshold and
                rsi2 < self.rsi2_long and
                close > sma200 and
                self._position != 1):
            self._position = 1; self._last_bar = i; return "buy"

        # Short: Z-Score hoch + RSI2 überkauft + unter SMA200
        if (z > self.zscore_threshold and
                rsi2 > self.rsi2_short and
                close < sma200 and
                self._position != -1):
            self._position = -1; self._last_bar = i; return "sell"

        # Exit: Z-Score normalisiert
        if self._position == 1 and z > -0.3:
            self._position = 0; return "flat"
        if self._position == -1 and z < 0.3:
            self._position = 0; return "flat"

        return "flat"

    def _recovery_signal(self, df: pd.DataFrame, i: int) -> str:
        """
        Erholungs-Regime: VIX faellt von hohem Niveau.
        Aggressiv Long wenn Markt ueber SMA50 dreht.
        """
        needed = ["rsi14", "sma50", "sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])

        # Long wenn Preis ueber SMA50 dreht und RSI steigt
        if (close > sma50 and
                float(prev["Close"]) <= float(prev["sma50"]) and
                rsi > 45 and
                self._position != 1):
            self._position = 1; self._last_bar = i; return "buy"

        # Exit wenn RSI overbought
        if self._position == 1 and rsi > 75:
            self._position = 0; return "flat"

        return "flat"


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Lade Daten...")
    df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = add_mr_indicators(df)

    # VIX laden und Regime bestimmen
    print("Lade VIX...")
    vix = load_vix(start="2021-01-01")
    df  = add_regime(df, vix)

    # Regime-Verteilung anzeigen
    regime_names = {0: "Crash", 1: "Trend", 2: "Range", 3: "Erholung"}
    print("\nRegime-Verteilung:")
    for r, name in regime_names.items():
        count = (df["regime"] == r).sum()
        pct   = count / len(df) * 100
        print(f"  {name:12s}: {count:6d} Bars ({pct:.1f}%)")
    print()

    cfg = BacktestConfig(
        symbol="NAS100",
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=100.0,
        risk_per_trade_pct=0.01,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    # Regime-Strategie testen
    print("Backtest Regime-Strategie...")
    bt = Backtester(
        strategy=RegimeStrategy(cooldown=5),
        config=cfg,
        df=df,
    )
    r = bt.run()

    if "error" not in r:
        print(f"  Trades:  {r['total_trades']}")
        print(f"  WR:      {r['win_rate']}")
        print(f"  PnL:     {r['total_pnl_pct']}")
        print(f"  MaxDD:   {r['max_drawdown']}")
        print(f"  Sharpe:  {r['sharpe_ratio']}")
        print(f"  TP/SL:   {r['tp_exits']}/{r['sl_exits']}")
        print()

        # Vergleich: nur Trend vs nur Range vs Regime
        print("Vergleich nach Regime:")
        for regime_id, name in regime_names.items():
            df_r = df[df["regime"] == regime_id]
            if len(df_r) < 210:
                continue
            bt_r = Backtester(
                strategy=RegimeStrategy(cooldown=5),
                config=cfg,
                df=df_r,
            )
            r_r = bt_r.run()
            if "error" not in r_r and r_r["total_trades"] > 0:
                print(f"  {name:12s}: {r_r['total_trades']:3d} Trades | "
                      f"WR: {r_r['win_rate']:>6s} | "
                      f"PnL: {r_r['total_pnl_pct']:>8s}")
    else:
        print(f"  {r['error']}")