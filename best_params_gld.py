import sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

class MurphyTrendStrategy(BaseStrategy):
    def __init__(self, rsi_entry_cross=50.0, stoch_max_entry=60.0,
                 require_momentum=False, cooldown=5):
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

# GLD laden
print("Lade GLD...")
df = yf.download("GLD", start="2005-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars")

cfg = BacktestConfig(
    symbol="GLD", initial_balance=100_000,
    use_almanac_filter=False, pip_value_usd=10.0,
    risk_per_trade_pct=0.01,
    ftmo=FTMOConfig(initial_balance=100_000),
)

# Alle Kombinationen testen
from itertools import product

param_grid = {
    "rsi_entry_cross":  [40.0, 45.0, 50.0, 55.0, 60.0],
    "stoch_max_entry":  [50.0, 55.0, 60.0, 65.0, 70.0],
    "require_momentum": [True, False],
    "cooldown":         [3, 5, 8, 10],
}

results = []
keys   = list(param_grid.keys())
values = list(param_grid.values())

print(f"\nTeste {len(list(product(*values)))} Kombinationen...")

for combo in product(*values):
    params = dict(zip(keys, combo))
    bt = Backtester(strategy=MurphyTrendStrategy(**params), config=cfg, df=df)
    r  = bt.run()
    if "error" in r or r["total_trades"] < 10:
        continue
    pnl    = float(r["total_pnl_pct"].strip("%"))
    sharpe = r["sharpe_ratio"]
    dd     = float(r["max_drawdown"].strip("%"))
    n      = r["total_trades"]
    score  = sharpe * (n ** 0.5)  # Sharpe gewichtet nach Trade-Anzahl
    results.append({**params, "trades": n, "wr": r["win_rate"],
                    "pnl": pnl, "maxdd": dd, "sharpe": sharpe, "score": score})

results.sort(key=lambda x: x["score"], reverse=True)

print()
print("Top 10 Parameter-Kombinationen fuer GLD:")
print(f"{'RSI':>5} {'Stoch':>6} {'Mom':>5} {'CD':>4} {'Trades':>7} {'WR':>7} {'PnL':>8} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 65)
for r in results[:10]:
    print(f"{r['rsi_entry_cross']:>5.0f}"
          f"{r['stoch_max_entry']:>7.0f}"
          f"{'T' if r['require_momentum'] else 'F':>5}"
          f"{r['cooldown']:>4}"
          f"{r['trades']:>7}"
          f"{r['wr']:>8}"
          f"{r['pnl']:>+8.2f}%"
          f"{r['maxdd']:>+8.2f}%"
          f"{r['sharpe']:>7.2f}")

print()
print(f"Beste Parameter:")
best = results[0]
print(f"  rsi_entry_cross:  {best['rsi_entry_cross']}")
print(f"  stoch_max_entry:  {best['stoch_max_entry']}")
print(f"  require_momentum: {best['require_momentum']}")
print(f"  cooldown:         {best['cooldown']}")