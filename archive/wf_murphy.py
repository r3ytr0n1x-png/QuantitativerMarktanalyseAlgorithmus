import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig
import pandas as pd
import numpy as np


class MurphyTrendStrategy(BaseStrategy):
    def __init__(self, rsi_entry_cross=50.0, stoch_max_entry=60.0,
                 require_momentum=True, cooldown=5):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.require_momentum = require_momentum
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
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
        std   = float(row["stoch_d"])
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
        stoch_bull = (stk > std) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear = (stk < std) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_bull   = (mom > 0 and mom > mom_p) if self.require_momentum else True
        mom_bear   = (mom < 0 and mom < mom_p) if self.require_momentum else True

        if trend_up and (rsi_recovery or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rejection or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


PLOT_DIR = Path("output")
PLOT_DIR.mkdir(exist_ok=True)

SYMBOLE = {
    "QQQ":    ("NAS100", 100.0),
    "^GDAXI": ("DAX",      1.3),
}

param_grid = {
    "rsi_entry_cross":  [45.0, 50.0, 55.0],
    "stoch_max_entry":  [55.0, 60.0, 65.0],
    "require_momentum": [True, False],
    "cooldown":         [3, 5],
}

for ticker, (symbol, pip_val) in SYMBOLE.items():
    print(f"\n{'='*60}")
    print(f"Walk-Forward: {symbol}")
    print(f"{'='*60}")

    df = yf.download(ticker, start="2010-01-01", progress=False, multi_level_index=False)
    df.columns = [c.capitalize() for c in df.columns]
    df.index.name = "Date"
    df = df[["Open","High","Low","Close","Volume"]].dropna()
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")

    cfg = BacktestConfig(
        symbol=symbol,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    wf = WalkForwardTester(
        df=df,
        strategy_cls=MurphyTrendStrategy,
        param_grid=param_grid,
        bt_config=cfg,
        wf_config=WFConfig(
            is_bars=504,
            oos_bars=252,
            step_bars=126,
            min_is_trades=5,
        ),
    )

    print("  Walk-Forward laeuft...")
    results = wf.run(verbose=False)

    if "error" in results:
        print(f"  Fehler: {results['error']}")
        continue

    print(f"  Windows:    {results['num_windows']}")
    print(f"  OOS Trades: {results['total_oos_trades']}")
    print(f"  WFE:        {results['wfe']}")
    print(f"  OOS Sharpe: {results['oos_sharpe']}")
    print(f"  OOS Return: {results['total_oos_return']}")
    print(f"  OOS MaxDD:  {results['oos_max_dd']}")
    print(f"  Verdict:    {results['verdict']}")

    # Chart
    try:
        eq  = results["combined_equity"]
        wins = results["windows"]
        fig, axes = plt.subplots(2, 1, figsize=(14, 8))

        axes[0].plot(eq.values, color="#3B8BD4", linewidth=1.5, label="OOS Equity")
        axes[0].axhline(100_000, color="gray",  linestyle="--", alpha=0.5)
        axes[0].axhline(110_000, color="green", linestyle=":",  alpha=0.7, label="+10% Ziel")
        axes[0].axhline(90_000,  color="red",   linestyle=":",  alpha=0.7, label="-10% Limit")
        axes[0].set_title(
            f"{symbol} OOS Equity | WFE: {results['wfe']} | "
            f"Return: {results['total_oos_return']} | Sharpe: {results['oos_sharpe']}"
        )
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.2)
        axes[0].set_ylabel("USD")

        x     = range(len(wins))
        is_r  = [w.is_return  * 100 for w in wins]
        oos_r = [w.oos_return * 100 for w in wins]
        axes[1].bar([i - 0.2 for i in x], is_r,  0.4, label="IS %",  color="#3B8BD4", alpha=0.8)
        axes[1].bar([i + 0.2 for i in x], oos_r, 0.4, label="OOS %", color="#1D9E75", alpha=0.8)
        axes[1].axhline(0, color="gray", linewidth=0.5)
        axes[1].set_title("IS vs OOS Return pro Fenster")
        axes[1].set_xticks(list(x))
        axes[1].set_xticklabels([f"W{i+1}" for i in x], fontsize=8)
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.2)
        axes[1].set_ylabel("Return %")

        plt.tight_layout()
        out_path = PLOT_DIR / f"wf_{symbol}.png"
        plt.savefig(str(out_path), dpi=150)
        plt.close()
        print(f"  Chart: {out_path.resolve()}")
    except Exception as e:
        print(f"  Chart-Fehler: {e}")

print()
print("WFE >= 0.6 -> Robust -> Demo-Trading starten")
print("WFE >= 0.4 -> Borderline -> weiter optimieren")
print("WFE <  0.4 -> Overfit -> ueberdenken")