import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.ttm_squeeze import compute_ttm_squeeze
from strategies.candle_pattern_strategy import CandlePatternStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

CONFIGS = [
    ("XAUUSD_15m_full.parquet",  1.0,   "XAUUSD 15m", "2021-01-01"),
    ("SP500_15m_full.parquet",   100.0, "SP500 15m",  "2021-01-01"),
    ("NAS100_15m_full.parquet",  100.0, "NAS100 15m", "2021-01-01"),
]

param_grid = {
    "min_candle_score":   [2, 3, 4],
    "use_squeeze_filter": [True, False],
    "use_trend_filter":   [True, False],
    "cooldown":           [3, 4, 6],
}

class CandleWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            strategy = CandlePatternStrategy(**params)
            bt = Backtester(strategy=strategy, config=self.bt_config, df=df_slice)
            return bt.run()
        except Exception:
            return None

print("=" * 65)
print("Candlestick Pattern Backtest + Walk-Forward")
print("=" * 65)

for filename, pip_val, name, start in CONFIGS:
    print(f"\n{name}:")
    path = CACHE / filename
    if not path.exists():
        print(f"  nicht gefunden")
        continue

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Open","High","Low","Close"])
    df = df[df.index >= start]
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = compute_ttm_squeeze(df)
    print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")

    cfg = BacktestConfig(
        symbol=name,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        risk_per_trade_pct=0.005,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    # Vollstaendiger Backtest
    bt = Backtester(
        strategy=CandlePatternStrategy(
            min_candle_score=3,
            use_squeeze_filter=True,
            use_trend_filter=True,
            cooldown=4,
        ),
        config=cfg, df=df,
    )
    r = bt.run()
    if "error" not in r:
        pnl   = float(r["total_pnl_pct"].strip("%"))
        years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
        print(f"  Backtest: {r['total_trades']} Trades | "
              f"WR: {r['win_rate']} | "
              f"PnL: {r['total_pnl_pct']} | "
              f"p.a.: {pnl/years:+.2f}% | "
              f"MaxDD: {r['max_drawdown']}")
    else:
        print(f"  kein Trade")

    # Walk-Forward
    print(f"  Walk-Forward...")
    wf = CandleWFTester(
        df=df,
        strategy_cls=CandlePatternStrategy,
        param_grid=param_grid,
        bt_config=cfg,
        wf_config=WFConfig(
            is_bars=8736,
            oos_bars=2912,
            step_bars=2912,
            min_is_trades=20,
        ),
    )
    results = wf.run(verbose=False)
    if "error" not in results:
        print(f"  WFE:        {results['wfe']}")
        print(f"  OOS Return: {results['total_oos_return']}")
        print(f"  OOS MaxDD:  {results['oos_max_dd']}")
        print(f"  OOS Trades: {results['total_oos_trades']}")
        print(f"  Verdict:    {results['verdict']}")
    else:
        print(f"  {results['error']}")