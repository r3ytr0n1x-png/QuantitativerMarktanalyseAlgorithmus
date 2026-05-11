"""
TTM Squeeze Backtest
=====================
"""
import sys
import pandas as pd
import numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.ttm_squeeze import compute_ttm_squeeze, TTMSqueezeStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

CONFIGS = [
    # (dateiname,                   pip_val, name,           start)
    ("XAUUSD_15m_full.parquet",     1.0,    "XAUUSD 15m",   "2021-01-01"),
    ("NAS100_15m_full.parquet",     100.0,  "NAS100 15m",   "2021-01-01"),
    ("SP500_15m_full.parquet",      100.0,  "SP500 15m",    "2021-01-01"),
    ("EURUSD_15m.parquet",          10.0,   "EURUSD 15m",   "2024-09-01"),
    ("GBPUSD_15m.parquet",          10.0,   "GBPUSD 15m",   "2024-09-01"),
]

print("=" * 70)
print("TTM Squeeze Backtest — John Carter Strategie")
print("=" * 70)
print()

results = []

for filename, pip_val, name, start in CONFIGS:
    path = CACHE / filename
    if not path.exists():
        print(f"{name}: nicht gefunden")
        continue

    print(f"{name}:", end=" ")

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Open","High","Low","Close"])
    df = df[df.index >= start]

    # Indikatoren
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = compute_ttm_squeeze(df)

    print(f"{len(df)} Bars", end=" ")

    cfg = BacktestConfig(
        symbol=name,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        risk_per_trade_pct=0.005,   # 0.5% Risiko
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    try:
        bt = Backtester(
            strategy=TTMSqueezeStrategy(
                min_squeeze_bars=3,
                use_sma_filter=True,
                cooldown=5,
            ),
            config=cfg,
            df=df,
        )
        r = bt.run()

        if "error" not in r:
            pnl   = float(r["total_pnl_pct"].strip("%"))
            years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
            results.append({
                "name":   name,
                "trades": r["total_trades"],
                "wr":     r["win_rate"],
                "pnl":    r["total_pnl_pct"],
                "pnl_pa": round(pnl / years, 2),
                "maxdd":  r["max_drawdown"],
                "sharpe": r["sharpe_ratio"],
            })
            print(f"→ {r['total_trades']} Trades | "
                  f"WR: {r['win_rate']} | "
                  f"PnL: {r['total_pnl_pct']} | "
                  f"MaxDD: {r['max_drawdown']}")
        else:
            print(f"kein Trade")
    except Exception as e:
        print(f"Fehler: {e}")

print()
print("=" * 70)
print(f"{'Symbol':<15} {'Trades':>6} {'WR':>7} {'PnL':>9} "
      f"{'p.a.':>7} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 70)
for r in sorted(results, key=lambda x: x["pnl_pa"], reverse=True):
    print(f"{r['name']:<15}{r['trades']:>6}{r['wr']:>8}"
          f"{r['pnl']:>9}{r['pnl_pa']:>+7.2f}%"
          f"{r['maxdd']:>8}{r['sharpe']:>7}")