import sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig


class MurphyTrendStrategy(BaseStrategy):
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
        rsi_rec  = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rej  = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear = (stk < std_) and (stk_p >= std_p) and stk > (100-self.stoch_max_entry)
        mom_bull = (mom > 0 and mom > mom_p) if self.require_momentum else True
        mom_bear = (mom < 0 and mom < mom_p) if self.require_momentum else True
        if trend_up and (rsi_rec or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rej or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


print("Lade GLD...")
df = yf.download("GLD", start="2005-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")

cfg = BacktestConfig(
    symbol="GLD", initial_balance=100_000,
    use_almanac_filter=False, pip_value_usd=10.0,
    risk_per_trade_pct=0.01,
    ftmo=FTMOConfig(initial_balance=100_000),
)

# Enger Parameter-Grid um optimierte Parameter herum
param_grid = {
    "rsi_entry_cross":  [50.0, 55.0, 60.0],
    "stoch_max_entry":  [65.0, 70.0],
    "require_momentum": [False],
    "cooldown":         [5, 8, 10],
}

class GLDWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            strategy = MurphyTrendStrategy(**params)
            bt = Backtester(strategy=strategy, config=self.bt_config, df=df_slice)
            return bt.run()
        except Exception:
            return None

wf = GLDWFTester(
    df=df,
    strategy_cls=MurphyTrendStrategy,
    param_grid=param_grid,
    bt_config=cfg,
    wf_config=WFConfig(
        is_bars=756,
        oos_bars=252,
        step_bars=126,
        min_is_trades=8,
    ),
)

print("\nWalk-Forward (IS=3J, OOS=1J)...")
results = wf.run(verbose=True)

if "error" not in results:
    print()
    print("=" * 55)
    print(f"WFE:        {results['wfe']}")
    print(f"OOS Return: {results['total_oos_return']}")
    print(f"OOS MaxDD:  {results['oos_max_dd']}")
    print(f"OOS Trades: {results['total_oos_trades']}")
    print(f"Verdict:    {results['verdict']}")
    print("=" * 55)
else:
    print(f"Fehler: {results['error']}")