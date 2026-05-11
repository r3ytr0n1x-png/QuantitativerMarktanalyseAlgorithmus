"""
Multi-Strategie System
=======================
Verschiedene Strategien fuer verschiedene Symbole basierend auf
Walk-Forward Validierung und Marktcharakteristik.

Symbol → Strategie Mapping:
  GLD:  Murphy Trend (optimiert, WFE 1.59)
  NQ:   Ichimoku Trend (starke Trends)
  GC:   Fibonacci Retracement (klare Swings)
  EEM:  Mean Reversion (Range-lastig)
  BTC:  Ichimoku + Momentum (24/7)
"""

import sys
import pandas as pd
import numpy as np
import yfinance as yf
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")


# ---------------------------------------------------------------------------
# Indikatoren
# ---------------------------------------------------------------------------

def add_ichimoku(df: pd.DataFrame,
                 tenkan=9, kijun=26, senkou_b=52) -> pd.DataFrame:
    df = df.copy()
    high = df["High"]; low = df["Low"]

    df["tenkan"]   = (high.rolling(tenkan).max()   + low.rolling(tenkan).min())   / 2
    df["kijun"]    = (high.rolling(kijun).max()    + low.rolling(kijun).min())    / 2
    df["senkou_a"] = ((df["tenkan"] + df["kijun"]) / 2).shift(kijun)
    df["senkou_b"] = ((high.rolling(senkou_b).max() + low.rolling(senkou_b).min()) / 2).shift(kijun)
    df["chikou"]   = df["Close"].shift(-kijun)
    return df


def add_fibonacci(df: pd.DataFrame, lookback=50) -> pd.DataFrame:
    """Fibonacci Retracement Levels basierend auf letztem Swing."""
    df = df.copy()
    df["fib_high"] = df["High"].rolling(lookback).max()
    df["fib_low"]  = df["Low"].rolling(lookback).min()
    rng = df["fib_high"] - df["fib_low"]

    # Key Fibonacci Levels
    df["fib_236"] = df["fib_high"] - rng * 0.236
    df["fib_382"] = df["fib_high"] - rng * 0.382
    df["fib_500"] = df["fib_high"] - rng * 0.500
    df["fib_618"] = df["fib_high"] - rng * 0.618
    df["fib_786"] = df["fib_high"] - rng * 0.786
    return df


# ---------------------------------------------------------------------------
# Strategien
# ---------------------------------------------------------------------------

class MurphyGLDStrategy(BaseStrategy):
    """
    Murphy Trend optimiert fuer GLD.
    Beste Parameter: RSI=55, Stoch=70, CD=8
    WFE 1.59, OOS MaxDD -1.46%
    """
    def __init__(self, rsi_entry_cross=55.0, stoch_max_entry=70.0,
                 require_momentum=False, cooldown=8):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.require_momentum = require_momentum
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df, i):
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row  = df.iloc[i]; prev = df.iloc[i-1]
        close = float(row["Close"]); rsi = float(row["rsi14"])
        rsi_p = float(prev["rsi14"]); stk = float(row["stoch_k"])
        std_  = float(row["stoch_d"]); stk_p = float(prev["stoch_k"])
        std_p = float(prev["stoch_d"]); sma50 = float(row["sma50"])
        sma200 = float(row["sma200"]); mom = float(row["momentum10"])
        mom_p  = float(prev["momentum10"])
        trend_up   = close > sma50 > sma200
        trend_down = close < sma50 < sma200
        rsi_rec    = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rej    = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear = (stk < std_) and (stk_p >= std_p) and stk > (100-self.stoch_max_entry)
        mom_bull   = (mom > 0 and mom > mom_p) if self.require_momentum else True
        mom_bear   = (mom < 0 and mom < mom_p) if self.require_momentum else True
        if trend_up and (rsi_rec or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rej or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


class IchimokuStrategy(BaseStrategy):
    """
    Ichimoku Cloud Trend-Following.
    Fuer NQ und BTC — starke Trending-Maerkte.

    Entry: Tenkan/Kijun Cross + Preis ueber Kumo
    Exit:  Preis unter Kijun oder Tenkan/Kijun Cross zurueck
    """
    def __init__(self, cooldown=3, require_kumo=True):
        self.cooldown     = cooldown
        self.require_kumo = require_kumo
        self._last_bar    = -999
        self._position    = 0

    def generate_signal(self, df, i):
        if i < 60 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["tenkan","kijun","senkou_a","senkou_b","sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row  = df.iloc[i]; prev = df.iloc[i-1]
        close    = float(row["Close"])
        tenkan   = float(row["tenkan"])
        kijun    = float(row["kijun"])
        tenkan_p = float(prev["tenkan"])
        kijun_p  = float(prev["kijun"])
        senkou_a = float(row["senkou_a"])
        senkou_b = float(row["senkou_b"])
        sma200   = float(row["sma200"])

        kumo_top    = max(senkou_a, senkou_b)
        kumo_bottom = min(senkou_a, senkou_b)

        # Bullish Cross: Tenkan kreuzt Kijun nach oben
        bull_cross = tenkan_p <= kijun_p and tenkan > kijun
        # Bearish Cross: Tenkan kreuzt Kijun nach unten
        bear_cross = tenkan_p >= kijun_p and tenkan < kijun

        # Kumo Filter
        above_kumo = close > kumo_top   if self.require_kumo else True
        below_kumo = close < kumo_bottom if self.require_kumo else True

        # SMA200 Trend Filter
        trend_up   = close > sma200
        trend_down = close < sma200

        if bull_cross and above_kumo and trend_up and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if bear_cross and below_kumo and trend_down and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit
        if self._position == 1 and (close < kijun or bear_cross):
            self._position = 0; return "flat"
        if self._position == -1 and (close > kijun or bull_cross):
            self._position = 0; return "flat"

        return "flat"


class FibonacciRetracementStrategy(BaseStrategy):
    """
    Fibonacci Retracement Entry-Strategie.
    Fuer GC (Gold Futures) — klare Swing-Struktur.

    Konzept:
    1. Identifiziere Swing High/Low (letzter Trend)
    2. Warte auf Retracement zu 38.2% oder 61.8%
    3. Entry wenn RSI bestaetigt (nicht overbought/oversold)
    4. SL unter/ueber letztem Swing
    """
    def __init__(self, fib_level="618", cooldown=5, rsi_filter=True):
        self.fib_level  = fib_level   # "382", "500", "618"
        self.cooldown   = cooldown
        self.rsi_filter = rsi_filter
        self._last_bar  = -999
        self._position  = 0
        self._trend     = 0   # 1=up, -1=down

    def generate_signal(self, df, i):
        if i < 60 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["fib_382","fib_618","fib_236","sma50","sma200","rsi14"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])

        # Fibonacci Level auswaehlen
        level_map = {
            "382": float(row["fib_382"]),
            "500": float(row["fib_500"]),
            "618": float(row["fib_618"]),
        }
        fib = level_map.get(self.fib_level, float(row["fib_618"]))
        fib_236 = float(row["fib_236"])

        trend_up   = close > sma50 > sma200
        trend_down = close < sma50 < sma200

        # Long: Preis retraciert zu Fib-Level in Aufwärtstrend
        near_fib_long  = abs(close - fib) / fib < 0.005  # innerhalb 0.5%
        near_fib_short = abs(close - fib) / fib < 0.005

        rsi_ok_long  = rsi < 55 if self.rsi_filter else True
        rsi_ok_short = rsi > 45 if self.rsi_filter else True

        if trend_up and near_fib_long and rsi_ok_long and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and near_fib_short and rsi_ok_short and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit: Preis erreicht 23.6% Level (Profit) oder SMA50 (Stop)
        if self._position == 1 and (close >= fib_236 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (close <= fib_236 or close > sma50):
            self._position = 0; return "flat"

        return "flat"


class MeanReversionEEMStrategy(BaseStrategy):
    """
    Mean Reversion fuer EEM (Emerging Markets).
    Range-lastiger Markt mit klaren Mittelwert-Umkehrungen.
    """
    def __init__(self, zscore_threshold=1.5, cooldown=3):
        self.zscore_threshold = zscore_threshold
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df, i):
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["zscore_20","bb_lower","bb_upper","sma200","rsi14"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        z     = float(row["zscore_20"])
        bb_lo = float(row["bb_lower"])
        bb_up = float(row["bb_upper"])
        sma200 = float(row["sma200"])
        rsi    = float(row["rsi14"])

        long_score = sum([
            z < -self.zscore_threshold,
            close < bb_lo,
            close > sma200,
            rsi < 40,
        ])
        short_score = sum([
            z > self.zscore_threshold,
            close > bb_up,
            close < sma200,
            rsi > 60,
        ])

        if long_score >= 3 and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if short_score >= 3 and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and z > 0.3:
            self._position = 0; return "flat"
        if self._position == -1 and z < -0.3:
            self._position = 0; return "flat"

        return "flat"


# ---------------------------------------------------------------------------
# Daten laden
# ---------------------------------------------------------------------------

def load_symbol(ticker: str, pip_val: float) -> tuple:
    path = CACHE / f"{ticker}_1d.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df.index = pd.to_datetime(df.index).normalize()
        df = df.dropna(subset=["Open","High","Low","Close"])
        print(f"  Cache: {len(df)} Bars")
    else:
        yf_map = {"NQ": "NQ=F", "GC": "GC=F", "BTCUSD": "BTC-USD"}
        yf_ticker = yf_map.get(ticker, ticker)
        raw = yf.download(yf_ticker, start="2005-01-01", progress=False,
                          multi_level_index=False)
        raw.columns = [c.capitalize() for c in raw.columns]
        raw.index.name = "Date"
        df = raw[["Open","High","Low","Close","Volume"]].dropna()
        print(f"  yfinance: {len(df)} Bars")
    return df


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------

SYMBOL_CONFIGS = [
    # (ticker, pip_value, strategie_klasse, indikatoren_funktion, name)
    ("GLD",    10.0,  MurphyGLDStrategy,             ["basic","murphy"],           "Murphy Trend (optimiert)"),
    ("NQ",    100.0,  IchimokuStrategy,               ["basic","murphy","ichimoku"],"Ichimoku Trend"),
    ("GC",     10.0,  FibonacciRetracementStrategy,   ["basic","murphy","fib"],     "Fibonacci Retracement"),
    ("EEM",    10.0,  MeanReversionEEMStrategy,        ["basic","murphy","mr"],      "Mean Reversion"),
    ("BTCUSD",  1.0,  IchimokuStrategy,               ["basic","murphy","ichimoku"],"Ichimoku Trend"),
]

print("=" * 75)
print("Multi-Strategie Backtest")
print("=" * 75)
print()

results = []

for ticker, pip_val, strategy_cls, indicators, strat_name in SYMBOL_CONFIGS:
    print(f"{ticker} — {strat_name}:", end=" ")

    try:
        df = load_symbol(ticker, pip_val)
        df = df[df.index >= "2005-01-01"]

        # Indikatoren hinzufuegen
        if "basic"    in indicators: df = add_basic_indicators(df)
        if "murphy"   in indicators: df = add_murphy_indicators(df)
        if "ichimoku" in indicators: df = add_ichimoku(df)
        if "fib"      in indicators: df = add_fibonacci(df)
        if "mr"       in indicators: df = add_mr_indicators(df)

        cfg = BacktestConfig(
            symbol=ticker,
            initial_balance=100_000,
            use_almanac_filter=False,
            pip_value_usd=pip_val,
            risk_per_trade_pct=0.01,
            ftmo=FTMOConfig(initial_balance=100_000),
        )

        bt = Backtester(strategy=strategy_cls(), config=cfg, df=df)
        r  = bt.run()

        if "error" not in r:
            pnl   = float(r["total_pnl_pct"].strip("%"))
            years = (df.index[-1] - df.index[0]).days / 365.25
            results.append({
                "ticker":  ticker,
                "strategy": strat_name,
                "trades":  r["total_trades"],
                "wr":      r["win_rate"],
                "pnl":     r["total_pnl_pct"],
                "pnl_pa":  round(pnl / years, 2),
                "maxdd":   r["max_drawdown"],
                "sharpe":  r["sharpe_ratio"],
            })
            print(f"{r['total_trades']} Trades | WR: {r['win_rate']} | "
                  f"PnL: {r['total_pnl_pct']} | MaxDD: {r['max_drawdown']}")
        else:
            print(f"kein Trade")

    except Exception as e:
        print(f"Fehler: {e}")

print()
print("=" * 80)
print(f"{'Symbol':<10} {'Strategie':<25} {'Trades':>6} {'WR':>7} {'PnL':>9} {'p.a.':>7} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 80)
for r in sorted(results, key=lambda x: x["pnl_pa"], reverse=True):
    print(f"{r['ticker']:<10}{r['strategy']:<25}{r['trades']:>6}"
          f"{r['wr']:>8}{r['pnl']:>9}{r['pnl_pa']:>+7.2f}%"
          f"{r['maxdd']:>8}{r['sharpe']:>7}")

total_pa = sum(r["pnl_pa"] for r in results)
print("=" * 80)
print(f"{'Gesamt p.a. (alle Symbole addiert):':<50} {total_pa:>+.2f}%")