"""
Architect-Strategien Backtest
================================
"""
import sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators
from strategies.architect_strategy import (
    add_architect_indicators,
    GoldADXStrategy,
    VigorousStrategy,
    SharpshooterStrategy,
)
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

CONFIGS = [
    # (dateiname,                    pip_val, strategy_cls,         name,           start)
    ("XAUUSD_15m_full.parquet",      1.0,    GoldADXStrategy,      "Gold ADX 15m", "2021-01-01"),
    ("EURUSD_15m.parquet",           10.0,   VigorousStrategy,     "Vigorous EU",  "2024-09-01"),
    ("EURUSD_15m.parquet",           10.0,   SharpshooterStrategy, "Sharp EU 15m", "2024-09-01"),
    ("GBPUSD_15m.parquet",           10.0,   SharpshooterStrategy, "Sharp GU 15m", "2024-09-01"),
]

print("=" * 75)
print("Architect-Strategien Backtest")
print("=" * 75)
print()

results = []

for filename, pip_val, strategy_cls, name, start in CONFIGS:
    print(f"{name}:", end=" ")

    path = CACHE / filename
    if not path.exists():
        print(f"nicht gefunden: {filename}")
        continue

    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df.dropna(subset=["Open","High","Low","Close"])
    df = df[df.index >= start]
    print(f"{len(df)} Bars", end=" ")

    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = add_mr_indicators(df)
    df = add_architect_indicators(df)

    cfg = BacktestConfig(
        symbol=filename,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        risk_per_trade_pct=0.01,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    try:
        bt = Backtester(strategy=strategy_cls(), config=cfg, df=df)
        r  = bt.run()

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
print("=" * 75)
print(f"{'Strategie':<20} {'Trades':>6} {'WR':>7} {'PnL':>9} {'p.a.':>7} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 75)
for r in sorted(results, key=lambda x: x["pnl_pa"], reverse=True):
    print(f"{r['name']:<20}{r['trades']:>6}{r['wr']:>8}"
          f"{r['pnl']:>9}{r['pnl_pa']:>+7.2f}%"
          f"{r['maxdd']:>8}{r['sharpe']:>7}")