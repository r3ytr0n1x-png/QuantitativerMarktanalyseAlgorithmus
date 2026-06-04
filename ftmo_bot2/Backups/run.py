"""
FTMO Bot 2 — Haupttest
========================
Saubere Architektur, minimale Abhängigkeiten.
"""

import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

from data.loader import load
from indicators.core import add_all
from strategies.ttm_engulfing import TTMEngulfingStrategy
from backtesting.engine import Engine, EngineConfig
from backtesting.walk_forward import WalkForward

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

CONFIGS = [
    ("XAUUSD_15m_full.parquet",  1.0,   "XAUUSD 15m"),
    ("SP500_15m_full.parquet",   100.0, "SP500 15m"),
    ("NAS100_15m_full.parquet",  100.0, "NAS100 15m"),
]

# Nur 12 Kombinationen — kein Overfitting
PARAM_GRID = {
    "min_squeeze_bars": [3, 5, 8],
    "atr_sl_mult":      [1.8, 2.2, 2.6],
    "cooldown":         [4, 6],
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

print("=" * 65)
print("FTMO Bot 2 — TTM Engulfing Strategie")
print("Next-Bar Execution | Equity-basiertes Sizing | FTMO Guard")
print(f"Parameter-Grid: {3*3*2} Kombinationen")
print("=" * 65)

for filename, pip_val, name in CONFIGS:
    print(f"\n{'─'*55}")
    print(f"{name}:")

    try:
        df = load(filename, start="2021-01-01")
    except Exception as e:
        print(f"  Fehler: {e}"); continue

    df = add_all(df)
    print(f"  {len(df)} Bars  {df.index[0].date()} → {df.index[-1].date()}")

    cfg = EngineConfig(
        initial_balance=100_000,
        risk_per_trade=0.005,
        pip_value=pip_val,
        spread_pips=0.5,
        slippage_pips=1.0,
        max_daily_dd=0.045,
        max_total_dd=0.09,
    )

    # Vollständiger Backtest mit Standard-Params
    strategy = TTMEngulfingStrategy(min_squeeze_bars=3, atr_sl_mult=2.2, cooldown=4)
    engine   = Engine(strategy, cfg)
    r        = engine.run(df)

    if "error" not in r:
        pnl   = float(r["total_pnl_pct"].strip("%"))
        years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
        print(f"  Backtest:  {r['total_trades']} Trades | "
              f"WR: {r['win_rate']} | "
              f"PnL: {r['total_pnl_pct']} | "
              f"p.a.: {pnl/years:+.2f}% | "
              f"MaxDD: {r['max_drawdown']} | "
              f"Sharpe: {r['sharpe_ratio']}")
    else:
        print(f"  {r['error']}")

    # Walk-Forward
    print(f"  Walk-Forward...")
    wf = WalkForward(
        strategy_cls=TTMEngulfingStrategy,
        param_grid=PARAM_GRID,
        engine_cfg=cfg,
        is_bars=8736,
        oos_bars=2912,
        step_bars=2912,
        min_is_trades=10,
    )
    result = wf.run(df, verbose=False)

    if "error" not in result:
        print(f"  WFE:        {result['wfe']}")
        print(f"  OOS Return: {result['total_oos_return']}")
        print(f"  OOS MaxDD:  {result['avg_oos_dd']}")
        print(f"  OOS Trades: {result['total_oos_trades']}")
        print(f"  Verdict:    {result['verdict']}")
    else:
        print(f"  {result['error']}")
