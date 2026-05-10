import sys
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators, MurphyStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

print("Lade NAS100 Daten...")
df = yf.download("QQQ", start="2015-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
print()

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    ftmo=FTMOConfig(initial_balance=100_000),
)

configs = [
    ("Murphy min=2 kein Trend", MurphyStrategy(min_signals=2, use_trend_filter=False, cooldown=3)),
    ("Murphy min=2 mit Trend",  MurphyStrategy(min_signals=2, use_trend_filter=True,  cooldown=3)),
    ("Murphy min=1 kein Trend", MurphyStrategy(min_signals=1, use_trend_filter=False, cooldown=2)),
]

print(f"{'Konfiguration':<30} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 70)

for name, strat in configs:
    bt = Backtester(strategy=strat, config=cfg, df=df)
    r  = bt.run()
    if "error" in r:
        print(f"{name:<30} kein Trade")
    else:
        print(
            f"{name:<30}"
            f"{r['total_trades']:>6}"
            f"{r['win_rate']:>8}"
            f"{r['total_pnl_pct']:>9}"
            f"{r['max_drawdown']:>8}"
            f"{r['sharpe_ratio']:>7}"
        )