"""
Advanced Backtesting Analysis
================================
1. Monte Carlo Simulation
2. Anchored Walk-Forward
3. Out-of-Universe Test
4. Regime-gefilterter Backtest
"""

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import product
sys.path.insert(0, '.')

from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.ttm_squeeze import compute_ttm_squeeze, TTMSqueezeStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

OUTPUT = Path("output")
OUTPUT.mkdir(exist_ok=True)
CACHE  = Path("data/cache")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _param_combinations(grid: dict) -> list[dict]:
    keys   = list(grid.keys())
    values = list(grid.values())
    return [dict(zip(keys, combo)) for combo in product(*values)]


# ---------------------------------------------------------------------------
# 1. Monte Carlo Simulation
# ---------------------------------------------------------------------------

def monte_carlo(
    trades:      list[float],
    n_sims:      int   = 1000,
    initial_bal: float = 100_000,
    bootstrap:   bool  = True,
) -> dict:
    """
    Monte Carlo Simulation mit Bootstrap-Resampling.

    bootstrap=True (Standard):
        Zieht n Trades MIT Zurücklegen aus dem Trade-Pool.
        → Erzeugt echte Varianz auch bei wenigen Trades.
        → Simuliert realistische zukünftige Trade-Sequenzen.

    bootstrap=False:
        Nur Permutation (alte Methode).
        → Bei wenigen Trades fast keine Varianz (Additionskommutativität).
    """
    if not trades:
        return {}

    trades_arr = np.array(trades)
    n_trades   = len(trades_arr)

    results = []
    for _ in range(n_sims):
        if bootstrap:
            # Bootstrap: n Trades mit Zurücklegen ziehen
            sample = trades_arr[np.random.randint(0, n_trades, size=n_trades)]
        else:
            sample = np.random.permutation(trades_arr)

        equity = np.empty(n_trades + 1)
        equity[0] = initial_bal
        equity[1:] = initial_bal + np.cumsum(sample)
        dd = (equity - np.maximum.accumulate(equity)) / initial_bal
        results.append({
            "final_equity": equity[-1],
            "total_return": (equity[-1] - initial_bal) / initial_bal,
            "max_dd":       dd.min(),
        })

    df = pd.DataFrame(results)
    return {
        "mean_return":    df["total_return"].mean(),
        "median_return":  df["total_return"].median(),
        "p5_return":      df["total_return"].quantile(0.05),
        "p95_return":     df["total_return"].quantile(0.95),
        "mean_dd":        df["max_dd"].mean(),
        "worst_dd":       df["max_dd"].min(),
        "p95_dd":         df["max_dd"].quantile(0.95),
        "pct_profitable": (df["total_return"] > 0).mean(),
        "raw":            df,
    }


def plot_monte_carlo(mc: dict, name: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def safe_bins(data: np.ndarray, max_bins: int = 50) -> int:
        """Verhindert 'Too many bins' wenn Varianz sehr klein ist."""
        unique = len(np.unique(np.round(data, 8)))
        return max(min(max_bins, unique), 1)

    ret_data = mc["raw"]["total_return"].values * 100
    dd_data  = mc["raw"]["max_dd"].values * 100

    axes[0].hist(ret_data, bins=safe_bins(ret_data),
                 color="#3B8BD4", alpha=0.7, edgecolor="white")
    axes[0].axvline(mc["mean_return"] * 100, color="green",
                    linestyle="--", label=f"Mean: {mc['mean_return']:.1%}")
    axes[0].axvline(mc["p5_return"] * 100, color="red",
                    linestyle=":", label=f"P5: {mc['p5_return']:.1%}")
    axes[0].axvline(mc["p95_return"] * 100, color="orange",
                    linestyle=":", label=f"P95: {mc['p95_return']:.1%}")
    axes[0].set_title(f"Return Verteilung — {name}\n(Bootstrap MC, 1000 Runs)")
    axes[0].set_xlabel("Total Return %")
    axes[0].legend()
    axes[0].grid(True, alpha=0.2)

    axes[1].hist(dd_data, bins=safe_bins(dd_data),
                 color="#E74C3C", alpha=0.7, edgecolor="white")
    axes[1].axvline(mc["mean_dd"] * 100, color="orange",
                    linestyle="--", label=f"Mean DD: {mc['mean_dd']:.1%}")
    axes[1].axvline(mc["worst_dd"] * 100, color="red",
                    linestyle=":", label=f"Worst: {mc['worst_dd']:.1%}")
    axes[1].axvline(-10, color="black", linestyle="-",
                    linewidth=2, label="FTMO Limit -10%")
    axes[1].set_title(f"MaxDD Verteilung — {name}\n(Bootstrap MC, 1000 Runs)")
    axes[1].set_xlabel("Max Drawdown %")
    axes[1].legend()
    axes[1].grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig(OUTPUT / f"monte_carlo_{name.replace(' ','_')}.png", dpi=150)
    plt.close()
    print(f"  Chart: output/monte_carlo_{name.replace(' ','_')}.png")


# ---------------------------------------------------------------------------
# 2. Anchored Walk-Forward
# ---------------------------------------------------------------------------

def anchored_walk_forward(
    df:          pd.DataFrame,
    strategy_cls,
    param_grid:  dict,
    bt_config:   BacktestConfig,
    oos_size:    int = 2912,
    min_trades:  int = 15,
) -> dict:
    """
    IS-Start immer fix (Anfang der Daten).
    OOS waechst mit jedem Schritt.
    Robuster als Rolling WF gegen Overfitting.
    """
    n         = len(df)
    combos    = _param_combinations(param_grid)
    windows   = []
    min_is    = oos_size * 2
    oos_start = min_is

    while oos_start + oos_size <= n:
        oos_end = oos_start + oos_size
        df_is   = df.iloc[0:oos_start]
        df_oos  = df.iloc[oos_start:oos_end]

        # IS Optimierung
        best_score  = -np.inf
        best_params = None

        for params in combos:
            try:
                strategy = strategy_cls(**params)
                bt = Backtester(strategy=strategy, config=bt_config, df=df_is)
                r  = bt.run()
                if "error" in r or r["total_trades"] < min_trades:
                    continue
                score = r["sharpe_ratio"] * np.sqrt(r["total_trades"])
                if score > best_score:
                    best_score  = score
                    best_params = params
            except Exception:
                continue

        if best_params is None:
            oos_start += oos_size
            continue

        # IS Return mit best_params (für WFE)
        is_ret = None
        try:
            bt_is = Backtester(strategy=strategy_cls(**best_params), config=bt_config, df=df_is)
            r_is  = bt_is.run()
            if "error" not in r_is and r_is["total_trades"] > 0:
                is_ret = float(r_is["total_pnl_pct"].strip("%")) / 100
        except Exception:
            pass

        # OOS Test
        try:
            strategy = strategy_cls(**best_params)
            bt = Backtester(strategy=strategy, config=bt_config, df=df_oos)
            r  = bt.run()
            if "error" not in r:
                oos_ret = float(r["total_pnl_pct"].strip("%")) / 100
                oos_dd  = float(r["max_drawdown"].strip("%")) / 100
                wfe     = (oos_ret / is_ret) if (is_ret and is_ret != 0) else None
                windows.append({
                    "is_end":     df_is.index[-1],
                    "oos_start":  df_oos.index[0],
                    "oos_end":    df_oos.index[-1],
                    "is_size":    len(df_is),
                    "params":     best_params,
                    "is_return":  is_ret,
                    "oos_return": oos_ret,
                    "oos_dd":     oos_dd,
                    "oos_trades": r["total_trades"],
                    "wfe":        wfe,
                })
        except Exception:
            pass

        oos_start += oos_size

    if not windows:
        return {"error": "No valid windows"}

    total_oos_return = sum(w["oos_return"] for w in windows)
    total_is_return  = sum(w["is_return"] for w in windows if w["is_return"] is not None)
    avg_dd           = np.mean([w["oos_dd"] for w in windows])
    total_trades     = sum(w["oos_trades"] for w in windows)
    wfe_vals         = [w["wfe"] for w in windows if w["wfe"] is not None]
    avg_wfe          = np.mean(wfe_vals) if wfe_vals else None

    return {
        "windows":          len(windows),
        "total_oos_return": f"{total_oos_return:.2%}",
        "total_is_return":  f"{total_is_return:.2%}",
        "avg_wfe":          avg_wfe,
        "avg_oos_dd":       f"{avg_dd:.2%}",
        "total_oos_trades": total_trades,
        "windows_detail":   windows,
    }


# ---------------------------------------------------------------------------
# 3. Out-of-Universe Test
# ---------------------------------------------------------------------------

def out_of_universe_test(
    strategy_cls,
    params:             dict,
    bt_config_template: BacktestConfig,
    symbols:            list[tuple],
) -> pd.DataFrame:
    results = []

    for filename, pip_val, name in symbols:
        path = CACHE / filename
        if not path.exists():
            continue

        try:
            df = pd.read_parquet(path)
            df.index = pd.to_datetime(df.index)
            if df.index.tz is not None:
                df.index = df.index.tz_localize(None)
            df = df.dropna(subset=["Open","High","Low","Close"])
            df = df[df.index >= "2021-01-01"]
            df = add_basic_indicators(df)
            df = add_murphy_indicators(df)
            df = compute_ttm_squeeze(df)

            cfg = BacktestConfig(
                symbol=name,
                initial_balance=bt_config_template.initial_balance,
                use_almanac_filter=False,
                pip_value_usd=pip_val,
                risk_per_trade_pct=bt_config_template.risk_per_trade_pct,
                ftmo=FTMOConfig(
                    initial_balance=bt_config_template.initial_balance
                ),
            )

            bt = Backtester(strategy=strategy_cls(**params), config=cfg, df=df)
            r  = bt.run()

            if "error" not in r:
                pnl   = float(r["total_pnl_pct"].strip("%"))
                years = max((df.index[-1] - df.index[0]).days / 365.25, 0.1)
                results.append({
                    "symbol": name,
                    "trades": r["total_trades"],
                    "wr":     r["win_rate"],
                    "pnl":    r["total_pnl_pct"],
                    "pnl_pa": f"{pnl/years:+.2f}%",
                    "maxdd":  r["max_drawdown"],
                    "sharpe": r["sharpe_ratio"],
                })

        except Exception as e:
            results.append({"symbol": name, "error": str(e)})

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 4. Regime-gefilterter Backtest
# ---------------------------------------------------------------------------

def regime_backtest(
    df:          pd.DataFrame,
    strategy_cls,
    params:      dict,
    bt_config:   BacktestConfig,
) -> dict:
    regimes = {
        "Bull 2021":     ("2021-01-01", "2021-12-31"),
        "Bear 2022":     ("2022-01-01", "2022-12-31"),
        "Recovery 2023": ("2023-01-01", "2023-12-31"),
        "Bull 2024":     ("2024-01-01", "2024-12-31"),
        "2025+":         ("2025-01-01", "2026-12-31"),
    }

    results = {}
    for regime_name, (start, end) in regimes.items():
        df_r = df[(df.index >= start) & (df.index <= end)]
        if len(df_r) < 500:
            continue
        try:
            bt = Backtester(
                strategy=strategy_cls(**params),
                config=bt_config,
                df=df_r,
            )
            r = bt.run()
            if "error" not in r:
                results[regime_name] = {
                    "trades": r["total_trades"],
                    "wr":     r["win_rate"],
                    "pnl":    r["total_pnl_pct"],
                    "maxdd":  r["max_drawdown"],
                    "sharpe": r["sharpe_ratio"],
                }
            else:
                results[regime_name] = {"error": r["error"]}
        except Exception as e:
            results[regime_name] = {"error": str(e)}

    return results


# ---------------------------------------------------------------------------
# Komplette Analyse Pipeline
# ---------------------------------------------------------------------------

def run_full_analysis(
    filename:    str,
    pip_val:     float,
    name:        str,
    strategy_cls,
    best_params: dict,
    param_grid:  dict,
    start:       str = "2020-07-01",
) -> None:
    print(f"\n{'='*65}")
    print(f"Advanced Analysis: {name}")
    print(f"{'='*65}")

    path = CACHE / filename
    df   = pd.read_parquet(path)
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
    bt = Backtester(strategy=strategy_cls(**best_params), config=cfg, df=df)
    r  = bt.run()
    if "error" in r:
        print(f"  Backtest Fehler: {r['error']}")
        return

    trades_pnl = [t.pnl for t in bt.trades]
    print(f"\n  Vollstaendiger Backtest:")
    print(f"    Trades:  {r['total_trades']}")
    print(f"    WR:      {r['win_rate']}")
    print(f"    PnL:     {r['total_pnl_pct']}")
    print(f"    MaxDD:   {r['max_drawdown']}")
    print(f"    Sharpe:  {r['sharpe_ratio']}")

    # 1. Monte Carlo
    print(f"\n  1. Monte Carlo Simulation (1000 Runs, Bootstrap)...")
    mc = monte_carlo(trades_pnl, n_sims=1000, bootstrap=True)
    if mc:
        print(f"    Mean Return:    {mc['mean_return']:.2%}")
        print(f"    P5 Return:      {mc['p5_return']:.2%}")
        print(f"    P95 Return:     {mc['p95_return']:.2%}")
        print(f"    Mean MaxDD:     {mc['mean_dd']:.2%}")
        print(f"    Worst MaxDD:    {mc['worst_dd']:.2%}")
        print(f"    P95 MaxDD:      {mc['p95_dd']:.2%}")
        print(f"    % Profitable:   {mc['pct_profitable']:.1%}")
        print(f"    FTMO Safe:      {'✅' if mc['p95_dd'] > -0.10 else '⚠️'}")
        plot_monte_carlo(mc, name)

    # 2. Anchored Walk-Forward
    print(f"\n  2. Anchored Walk-Forward...")
    awf = anchored_walk_forward(
        df=df, strategy_cls=strategy_cls,
        param_grid=param_grid, bt_config=cfg,
        oos_size=2912, min_trades=10,
    )
    if "error" not in awf:
        wfe_str = f"{awf['avg_wfe']:.3f}" if awf['avg_wfe'] is not None else "n/a"
        wfe_flag = " ✅" if awf['avg_wfe'] and awf['avg_wfe'] > 0.5 else (" ⚠️" if awf['avg_wfe'] else "")
        print(f"    Windows:        {awf['windows']}")
        print(f"    IS Return:      {awf['total_is_return']}")
        print(f"    OOS Return:     {awf['total_oos_return']}")
        print(f"    Avg WFE:        {wfe_str}{wfe_flag}  (OOS/IS, >0.5 gut)")
        print(f"    Avg OOS DD:     {awf['avg_oos_dd']}")
        print(f"    OOS Trades:     {awf['total_oos_trades']}")
    else:
        print(f"    {awf['error']}")

    # 3. Out-of-Universe Test
    print(f"\n  3. Out-of-Universe Test...")
    oou_symbols = [
        ("NAS100_15m_full.parquet", 100.0, "NAS100 15m"),
        ("XAUUSD_15m_full.parquet",   1.0, "XAUUSD 15m"),
        ("EURUSD_15m.parquet",       10.0, "EURUSD 15m"),
    ]
    oou = out_of_universe_test(
        strategy_cls=strategy_cls, params=best_params,
        bt_config_template=cfg, symbols=oou_symbols,
    )
    if not oou.empty:
        print(f"\n    {'Symbol':<15} {'Trades':>6} {'WR':>7} "
              f"{'PnL':>9} {'p.a.':>8} {'MaxDD':>8} {'Sharpe':>7}")
        print(f"    {'='*65}")
        for _, row in oou.iterrows():
            if "error" in row.index and pd.notna(row.get("error")):
                print(f"    {row['symbol']:<15} Fehler: {row.get('error','')}")
            else:
                print(f"    {str(row.get('symbol','')):<15}"
                      f"{int(row.get('trades',0)):>6}"
                      f"{str(row.get('wr','')):>8}"
                      f"{str(row.get('pnl','')):>9}"
                      f"{str(row.get('pnl_pa','')):>8}"
                      f"{str(row.get('maxdd','')):>8}"
                      f"{str(row.get('sharpe','')):>7}")

    # 4. Regime-Backtest
    print(f"\n  4. Regime-gefilterter Backtest...")
    regimes = regime_backtest(
        df=df, strategy_cls=strategy_cls,
        params=best_params, bt_config=cfg,
    )
    print(f"\n    {'Regime':<20} {'Trades':>6} {'WR':>7} "
          f"{'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
    print(f"    {'='*60}")
    for regime, res in regimes.items():
        if "error" in res:
            print(f"    {regime:<20} {res['error']}")
        else:
            print(f"    {regime:<20}"
                  f"{res['trades']:>6}"
                  f"{str(res['wr']):>8}"
                  f"{str(res['pnl']):>9}"
                  f"{str(res['maxdd']):>8}"
                  f"{str(res['sharpe']):>7}")

    print(f"\n{'='*65}")
    print("Analyse abgeschlossen!")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_full_analysis(
        filename     = "SP500_15m_full.parquet",
        pip_val      = 100.0,
        name         = "SP500 TTM Squeeze",
        strategy_cls = TTMSqueezeStrategy,
        best_params  = {
            "min_squeeze_bars": 3,
            "use_sma_filter":   True,
            "cooldown":         5,
        },
        param_grid = {
            "min_squeeze_bars": [2, 3, 5],
            "use_sma_filter":   [True, False],
            "cooldown":         [3, 5, 8],
        },
        start = "2020-07-01",
    )