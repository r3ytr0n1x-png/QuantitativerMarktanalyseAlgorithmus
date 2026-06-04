import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.ttm_squeeze import compute_ttm_squeeze, TTMSqueezeStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

param_grid = {
    "min_squeeze_bars": [2, 3, 5],
    "use_sma_filter":   [True, False],
    "cooldown":         [3, 5, 8],
}

class TTMWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            df_s = compute_ttm_squeeze(df_slice)
            strategy = TTMSqueezeStrategy(**params)
            bt = Backtester(strategy=strategy, config=self.bt_config, df=df_s)
            return bt.run()
        except Exception:
            return None

CONFIGS = [
    ("SP500_15m_full.parquet",  100.0, "SP500 15m"),
    ("NAS100_15m_full.parquet", 100.0, "NAS100 15m"),
]

print("=" * 60)
print("TTM Squeeze Walk-Forward")
print("=" * 60)

for filename, pip_val, name in CONFIGS:
    print(f"\n{name}:")
    path = CACHE / filename
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[df.index >= "2021-01-01"]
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

    wf = TTMWFTester(
        df=df,
        strategy_cls=TTMSqueezeStrategy,
        param_grid=param_grid,
        bt_config=cfg,
        wf_config=WFConfig(
            is_bars=8736,
            oos_bars=2912,
            step_bars=2912,
            min_is_trades=15,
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