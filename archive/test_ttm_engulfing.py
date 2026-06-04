"""
Test: TTM Squeeze + Engulfing (korrigiert)
"""
import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.ttm_engulfing_strategy import TTMEngulfingStrategy, compute_ttm_squeeze
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

# 16 Kombinationen — anti-overfitting
param_grid = {
    "min_squeeze_bars":  [3, 5],
    "use_engulf_filter": [True, False],
    "atr_sl_mult":       [1.8, 2.2],
    "cooldown":          [4, 6],
}

class TTMEngulfWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            df_s = compute_ttm_squeeze(df_slice)
            strategy = TTMEngulfingStrategy(**params)
            bt = Backtester(strategy=strategy,
                           config=self.bt_config, df=df_s)
            return bt.run()
        except Exception:
            return None

CONFIGS = [
    ("XAUUSD_15m_full.parquet",  1.0,   "XAUUSD 15m"),
    ("SP500_15m_full.parquet",   100.0, "SP500 15m"),
    ("NAS100_15m_full.parquet",  100.0, "NAS100 15m"),
]

print("=" * 65)
print("TTM Squeeze + Engulfing (Bug-Fix + ATR-only Exit)")
print("16 Parameter-Kombinationen")
print("=" * 65)

for filename, pip_val, name in CONFIGS:
    print(f"\n{'─'*55}")
    print(f"{name}:")
    path = CACHE / filename
    if not path.exists():
        print(f"  nicht gefunden")
        continue

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Open","High","Low","Close"])
    df = df[df.index >= "2021-01-01"]
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = compute_ttm_squeeze(df)
    print(f"  {len(df)} Bars  "
          f"{df.index[0].date()} bis {df.index[-1].date()}")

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
        strategy=TTMEngulfingStrategy(
            min_squeeze_bars=3,
            use_engulf_filter=True,
            atr_sl_mult=2.2,
            cooldown=4,
        ),
        config=cfg, df=df,
    )
    r = bt.run()
    if "error" not in r:
        pnl   = float(r["total_pnl_pct"].strip("%"))
        years = max((df.index[-1] - df.index[0]).days/365.25, 0.1)
        print(f"  Backtest: {r['total_trades']} Trades | "
              f"WR: {r['win_rate']} | "
              f"PnL: {r['total_pnl_pct']} | "
              f"p.a.: {pnl/years:+.2f}% | "
              f"MaxDD: {r['max_drawdown']} | "
              f"Sharpe: {r['sharpe_ratio']}")
    else:
        print(f"  kein Trade: {r['error']}")

    # Walk-Forward
    print(f"  Walk-Forward...")
    wf = TTMEngulfWFTester(
        df=df,
        strategy_cls=TTMEngulfingStrategy,
        param_grid=param_grid,
        bt_config=cfg,
        wf_config=WFConfig(
            is_bars=8736,
            oos_bars=2912,
            step_bars=2912,
            min_is_trades=10,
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
