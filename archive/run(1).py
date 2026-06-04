"""
FTMO Algorithmic Trading Bot — Main Entry Point
=================================================
Backtesting + Walk-Forward Validation for all strategies.

Usage:
    python run.py                    # Run full backtest
    python run.py --symbol XAUUSD   # Single symbol
    python run.py --wf               # Walk-Forward only

Environment Variables (for live trading):
    ALPACA_KEY      : Alpaca API Key
    ALPACA_SECRET   : Alpaca API Secret
    TELEGRAM_TOKEN  : Telegram Bot Token (optional)
    TELEGRAM_CHAT   : Telegram Chat ID (optional)
"""

import sys
import argparse
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load
from indicators.core import add_all
from strategies.ttm_engulfing import TTMBreakoutStrategy
from backtesting.engine import Engine, EngineConfig
from backtesting.walk_forward import WalkForward


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

CONFIGS = [
    # (filename,                    pip_value, is_gold, display_name)
    ("XAUUSD_15m_full.parquet",     1.0,       True,   "XAUUSD 15m"),
    ("SP500_15m_full.parquet",      100.0,     False,  "SP500 15m"),
    ("NAS100_15m_full.parquet",     100.0,     False,  "NAS100 15m"),
]

# Only 18 parameter combinations — prevents overfitting by design
PARAM_GRID = {
    "min_squeeze_bars": [5, 10, 15],
    "atr_sl_mult":      [1.8, 2.2, 2.6],
    "cooldown":         [4, 6],
}

DEFAULT_PARAMS = {
    "min_squeeze_bars": 5,
    "atr_sl_mult":      2.2,
    "cooldown":         4,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_engine_config(pip_value: float, is_gold: bool) -> EngineConfig:
    return EngineConfig(
        initial_balance=100_000,
        risk_per_trade=0.005,       # 0.5% equity per trade
        pip_value=pip_value,
        spread_pips=0.5,            # Realistic spread penalty
        slippage_pips=1.0,          # Realistic slippage penalty
        max_daily_dd=0.045,         # Hard stop at -4.5% (FTMO limit: -5%)
        max_total_dd=0.09,          # Hard stop at -9%  (FTMO limit: -10%)
        is_gold=is_gold,
    )


def print_backtest_result(r: dict, df: pd.DataFrame, name: str) -> None:
    if "error" in r:
        print(f"  No trades generated")
        return
    pnl   = float(r["total_pnl_pct"].strip("%"))
    years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
    tpm   = r["total_trades"] / (years * 12)
    print(f"  Trades:    {r['total_trades']} ({tpm:.1f}/month)")
    print(f"  Win Rate:  {r['win_rate']}")
    print(f"  PnL:       {r['total_pnl_pct']}  ({pnl/years:+.2f}% p.a.)")
    print(f"  Max DD:    {r['max_drawdown']}")
    print(f"  Sharpe:    {r['sharpe_ratio']}")


def print_wf_result(result: dict) -> None:
    if "error" in result:
        print(f"  Walk-Forward: {result['error']}")
        return
    print(f"  WFE:       {result['wfe']}")
    print(f"  OOS Return:{result['total_oos_return']}")
    print(f"  OOS MaxDD: {result['avg_oos_dd']}")
    print(f"  OOS Trades:{result['total_oos_trades']}")
    print(f"  Verdict:   {result['verdict']}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FTMO Algo Bot — Backtest")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Filter to single symbol (e.g. XAUUSD)")
    parser.add_argument("--wf", action="store_true",
                        help="Run Walk-Forward validation")
    parser.add_argument("--start", type=str, default="2021-01-01",
                        help="Backtest start date (default: 2021-01-01)")
    args = parser.parse_args()

    print("=" * 65)
    print("FTMO Algorithmic Trading Bot")
    print("Strategy: TTM Breakout (Squeeze Zone + Momentum + HTF EMA)")
    print(f"Parameter Grid: {3*3*2} combinations | Next-Bar Execution")
    print("=" * 65)

    configs = CONFIGS
    if args.symbol:
        configs = [c for c in CONFIGS if args.symbol.upper() in c[0]]
        if not configs:
            print(f"Symbol not found: {args.symbol}")
            return

    for filename, pip_val, is_gold, name in configs:
        print(f"\n{'─' * 55}")
        print(f"{name}:")

        # Load data
        try:
            df = load(filename, start=args.start)
        except FileNotFoundError:
            print(f"  Data not found: {filename}")
            print(f"  Export from TradingView and place in data/cache/")
            continue
        except Exception as e:
            print(f"  Error: {e}")
            continue

        # Add indicators
        df = add_all(df)
        print(f"  Bars: {len(df):,}  "
              f"({df.index[0].date()} → {df.index[-1].date()})")

        cfg = make_engine_config(pip_val, is_gold)

        # Backtest
        print(f"\n  [Backtest]")
        strategy = TTMBreakoutStrategy(**DEFAULT_PARAMS)
        engine   = Engine(strategy, cfg)
        r        = engine.run(df.copy())
        print_backtest_result(r, df, name)

        # Walk-Forward (optional)
        if args.wf:
            print(f"\n  [Walk-Forward — {len(list(__import__('itertools').product(*PARAM_GRID.values())))} combinations]")
            wf = WalkForward(
                strategy_cls=TTMBreakoutStrategy,
                param_grid=PARAM_GRID,
                engine_cfg=cfg,
                is_bars=8736,     # ~9 months of 15min bars
                oos_bars=2912,    # ~3 months of 15min bars
                step_bars=2912,
                min_is_trades=10,
            )
            result = wf.run(df, verbose=False)
            print_wf_result(result)

    print(f"\n{'=' * 65}")
    print("Done. Run with --wf flag for Walk-Forward validation.")


if __name__ == "__main__":
    main()
