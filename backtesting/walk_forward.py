"""
Walk-Forward Testing Engine
============================
Based on Kevin J. Davey's "Introduction To Algo Trading" (2018) and
his Strategy Factory® approach — Chapter 11, p.92-96:

  "For any algo you create, make sure you include an out-of-sample
   verification. Better yet, use the approach I employ, which is
   walkforward testing. Walkforward is a more complicated test method,
   but it gives you a lot of out-of-sample results to evaluate. This
   type of test is much more realistic than an optimized backtest."

Walk-Forward Mechanics
----------------------
1.  Split historical data into a rolling window of:
      - IN-SAMPLE (IS)  : optimise strategy parameters here
      - OUT-OF-SAMPLE (OOS) : run best IS params, never re-touch
2.  Slide the window forward by 'step_bars' and repeat.
3.  Stitch all OOS segments → the Walk-Forward Equity Curve.
4.  Compute Walk-Forward Efficiency (WFE):
      WFE = OOS_annual_return / IS_annual_return
      WFE > 0.5  → strategy likely robust (not curve-fitted)
      WFE < 0.3  → likely overfit — do NOT trade

Key insight from Davey:
  "Simpler strategies tend to work better on unseen, future market data.
   Anyone can create enough rules to perfectly fit history, but these
   strategies almost never work in the future."
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Callable, Any
from itertools import product


@dataclass
class WFWindow:
    """One walk-forward window result."""
    window_num:   int
    is_start:     pd.Timestamp
    is_end:       pd.Timestamp
    oos_start:    pd.Timestamp
    oos_end:      pd.Timestamp
    best_params:  dict
    is_return:    float     # annualised
    oos_return:   float     # annualised
    is_sharpe:    float
    oos_sharpe:   float
    is_max_dd:    float
    oos_max_dd:   float
    is_trades:    int
    oos_trades:   int
    oos_equity:   pd.Series = field(default_factory=pd.Series)


@dataclass
class WFConfig:
    """Walk-forward configuration."""
    is_bars:       int   = 252 * 3   # 3 years in-sample
    oos_bars:      int   = 252       # 1 year out-of-sample
    step_bars:     int   = 63        # slide by ~1 quarter
    min_is_trades: int   = 30        # reject windows with too few trades
    wfe_threshold: float = 0.40      # minimum WFE to consider strategy robust


class WalkForwardTester:
    """
    Anchored or rolling walk-forward tester.

    Parameters
    ----------
    df            : Full OHLCV + indicators DataFrame (DatetimeIndex)
    strategy_cls  : Strategy class (must have __init__ accepting **params)
    param_grid    : dict of {param_name: [values_to_try]}
    bt_config     : BacktestConfig to use as template (symbol, costs, etc.)
    wf_config     : WalkForwardConfig
    anchored      : If True, IS always starts at bar 0 (anchored WF).
                    If False, IS window slides too (rolling WF).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        strategy_cls: type,
        param_grid: dict[str, list],
        bt_config,          # BacktestConfig
        wf_config: WFConfig | None = None,
        anchored: bool = False,
    ):
        from backtesting.engine import Backtester, BacktestConfig

        self.df           = df
        self.strategy_cls = strategy_cls
        self.param_grid   = param_grid
        self.bt_config    = bt_config
        self.wf_config    = wf_config or WFConfig()
        self.anchored     = anchored
        self.windows: list[WFWindow] = []
        self._Backtester  = Backtester
        self._BTConfig    = BacktestConfig

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, verbose: bool = True) -> dict:
        """Run the full walk-forward test. Returns summary dict."""
        cfg = self.wf_config
        df  = self.df
        n   = len(df)

        if n < cfg.is_bars + cfg.oos_bars:
            raise ValueError(
                f"Not enough data: need {cfg.is_bars + cfg.oos_bars} bars, "
                f"have {n}. Reduce is_bars/oos_bars or fetch more history."
            )

        self.windows = []
        window_num = 0

        is_start_idx = 0

        while True:
            is_end_idx  = is_start_idx + cfg.is_bars - 1
            oos_start_idx = is_end_idx + 1
            oos_end_idx   = oos_start_idx + cfg.oos_bars - 1

            if oos_end_idx >= n:
                break

            is_df  = df.iloc[is_start_idx : is_end_idx + 1]
            oos_df = df.iloc[oos_start_idx : oos_end_idx + 1]

            if verbose:
                print(
                    f"  Window {window_num + 1}: "
                    f"IS {is_df.index[0].date()} → {is_df.index[-1].date()} | "
                    f"OOS {oos_df.index[0].date()} → {oos_df.index[-1].date()}"
                )

            # 1. Optimise on IS data
            best_params, is_result = self._optimise(is_df)

            if is_result is None or is_result.get("total_trades", 0) < cfg.min_is_trades:
                if verbose:
                    print(f"    ⚠ Skipped (too few IS trades or error)")
            else:
                # 2. Run OOS with best params (no touching!)
                oos_result = self._run_single(oos_df, best_params)

                if oos_result and "equity_curve" in oos_result:
                    win = WFWindow(
                        window_num  = window_num,
                        is_start    = is_df.index[0],
                        is_end      = is_df.index[-1],
                        oos_start   = oos_df.index[0],
                        oos_end     = oos_df.index[-1],
                        best_params = best_params,
                        is_return   = self._annualised_return(is_result),
                        oos_return  = self._annualised_return(oos_result),
                        is_sharpe   = float(is_result.get("sharpe_ratio", 0)),
                        oos_sharpe  = float(oos_result.get("sharpe_ratio", 0)),
                        is_max_dd   = self._pct_to_float(is_result.get("max_drawdown", "0%")),
                        oos_max_dd  = self._pct_to_float(oos_result.get("max_drawdown", "0%")),
                        is_trades   = int(is_result.get("total_trades", 0)),
                        oos_trades  = int(oos_result.get("total_trades", 0)),
                        oos_equity  = oos_result.get("equity_curve", pd.Series()),
                    )
                    self.windows.append(win)

            window_num += 1
            if self.anchored:
                # Anchored: IS start stays at 0, OOS slides forward
                is_start_idx = 0
                # But IS end extends with each step... simple approach: shift OOS
                is_start_idx = 0
                # Recalculate: IS always grows, OOS always the next cfg.step_bars
                is_end_idx  = is_end_idx + cfg.step_bars
                is_start_idx = 0  # anchored
                # Next loop: start from extended IS
                is_start_idx = is_end_idx + 1 - cfg.is_bars  # effectively stays 0
                # Re-anchor
                is_start_idx = 0
                break  # anchored = single IS optimisation, not rolling
            else:
                is_start_idx += cfg.step_bars

        if not self.windows:
            return {"error": "No valid walk-forward windows completed."}

        return self._summarise(verbose=verbose)

    # ------------------------------------------------------------------
    # Optimisation
    # ------------------------------------------------------------------

    def _optimise(self, is_df: pd.DataFrame) -> tuple[dict, dict | None]:
        """Grid-search over param_grid on IS data. Returns (best_params, best_result)."""
        best_score  = -np.inf
        best_params = {}
        best_result = None

        param_names  = list(self.param_grid.keys())
        param_values = list(self.param_grid.values())

        for combo in product(*param_values):
            params = dict(zip(param_names, combo))
            result = self._run_single(is_df, params)

            if result is None or result.get("total_trades", 0) < self.wf_config.min_is_trades:
                continue

            # Score: Sharpe * sqrt(trades) — rewards both quality and frequency
            sharpe = float(result.get("sharpe_ratio", 0))
            trades = int(result.get("total_trades", 1))
            score  = sharpe * np.sqrt(trades)

            if score > best_score:
                best_score  = score
                best_params = params
                best_result = result

        return best_params, best_result

    def _run_single(self, df_slice: pd.DataFrame, params: dict) -> dict | None:
        """Run backtest on a data slice with given params."""
        try:
            strategy = self.strategy_cls(**params)
            bt = self._Backtester(
                strategy=strategy,
                config=self.bt_config,
                df=df_slice,
            )
            return bt.run()
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def _summarise(self, verbose: bool = True) -> dict:
        wins = self.windows

        # Stitch OOS equity curves
        oos_equities = []
        prev_end = self.bt_config.initial_balance
        for w in wins:
            if len(w.oos_equity) == 0:
                continue
            # Chain: normalise to start at prev_end
            raw   = w.oos_equity
            ratio = prev_end / float(raw.iloc[0])
            scaled = raw * ratio
            oos_equities.append(scaled)
            prev_end = float(scaled.iloc[-1])

        if oos_equities:
            combined_equity = pd.concat(oos_equities, ignore_index=True)
        else:
            combined_equity = pd.Series([self.bt_config.initial_balance])

        # Walk-Forward Efficiency
        is_returns  = [w.is_return  for w in wins if w.is_return != 0]
        oos_returns = [w.oos_return for w in wins]
        avg_is      = np.mean(is_returns)  if is_returns  else 0
        avg_oos     = np.mean(oos_returns) if oos_returns else 0
        wfe         = avg_oos / avg_is if avg_is != 0 else 0

        # Combined OOS stats
        eq = combined_equity
        peak = eq.cummax()
        dd   = (eq - peak) / self.bt_config.initial_balance
        max_dd = float(dd.min())

        daily_ret = eq.pct_change().dropna()
        oos_sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() > 0 else 0

        total_oos_trades = sum(w.oos_trades for w in wins)
        final_equity     = float(eq.iloc[-1]) if len(eq) > 0 else self.bt_config.initial_balance
        total_return_pct = (final_equity - self.bt_config.initial_balance) / self.bt_config.initial_balance

        robust = wfe >= self.wf_config.wfe_threshold

        result = {
            "num_windows":        len(wins),
            "total_oos_trades":   total_oos_trades,
            "avg_is_return":      f"{avg_is:.2%}",
            "avg_oos_return":     f"{avg_oos:.2%}",
            "wfe":                round(wfe, 3),
            "wfe_threshold":      self.wf_config.wfe_threshold,
            "robust":             robust,
            "oos_sharpe":         round(oos_sharpe, 2),
            "oos_max_dd":         f"{max_dd:.2%}",
            "total_oos_return":   f"{total_return_pct:.2%}",
            "combined_equity":    combined_equity,
            "windows":            wins,
            "verdict":            self._verdict(wfe, max_dd, oos_sharpe),
        }

        if verbose:
            print("\n" + "="*60)
            print("WALK-FORWARD RESULTS")
            print("="*60)
            print(f"  Windows completed    : {len(wins)}")
            print(f"  Total OOS trades     : {total_oos_trades}")
            print(f"  Avg IS return (ann.) : {avg_is:.2%}")
            print(f"  Avg OOS return (ann.): {avg_oos:.2%}")
            print(f"  Walk-Forward Eff.    : {wfe:.3f}  (threshold: {self.wf_config.wfe_threshold})")
            print(f"  OOS Sharpe           : {oos_sharpe:.2f}")
            print(f"  OOS Max Drawdown     : {max_dd:.2%}")
            print(f"  Total OOS return     : {total_return_pct:.2%}")
            print(f"\n  ➜ Verdict: {result['verdict']}")
            print("="*60)

        return result

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _annualised_return(result: dict) -> float:
        pnl_pct_str = result.get("total_pnl_pct", "0%")
        try:
            raw = float(pnl_pct_str.strip("%")) / 100
        except Exception:
            return 0.0
        trades_df = result.get("trades_df")
        if trades_df is not None and len(trades_df) >= 2:
            try:
                days = (trades_df["exit"].max() - trades_df["entry"].min()).days
                if days > 0:
                    return raw * (365 / days)
            except Exception:
                pass
        return raw

    @staticmethod
    def _pct_to_float(pct_str: str) -> float:
        try:
            return float(str(pct_str).strip("%")) / 100
        except Exception:
            return 0.0

    @staticmethod
    def _verdict(wfe: float, max_dd: float, sharpe: float) -> str:
        if wfe >= 0.6 and sharpe >= 0.5 and max_dd > -0.08:
            return "✅ ROBUST — strategy survives out-of-sample, consider live testing"
        elif wfe >= 0.4 and max_dd > -0.10:
            return "🟡 BORDERLINE — mild curve-fitting, reduce position size, monitor closely"
        elif wfe > 0:
            return "🔶 WEAK — OOS much worse than IS, likely overfit. Do NOT trade."
        else:
            return "❌ FAILED — OOS loses money. Strategy is curve-fitted to history."

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def plot(self, results: dict | None = None) -> None:
        """Plot WF equity curve + per-window IS vs OOS comparison."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("pip install matplotlib")
            return

        if results is None:
            results = self._summarise(verbose=False)

        wins = results.get("windows", self.windows)
        eq   = results.get("combined_equity", pd.Series())

        fig  = plt.figure(figsize=(14, 9))
        gs   = gridspec.GridSpec(2, 2, hspace=0.4, wspace=0.35)

        # 1. Stitched OOS equity
        ax1 = fig.add_subplot(gs[0, :])
        ax1.plot(eq.values, color="#3B8BD4", linewidth=1.5, label="OOS equity (stitched)")
        ax1.axhline(self.bt_config.initial_balance, color="gray", linestyle="--", alpha=0.4)
        ax1.set_title(
            f"Walk-Forward OOS Equity  |  WFE: {results.get('wfe', 0):.3f}  |  "
            f"Sharpe: {results.get('oos_sharpe', 0)}  |  "
            f"{results.get('verdict', '')[:40]}"
        )
        ax1.set_ylabel("USD")
        ax1.legend()
        ax1.grid(True, alpha=0.2)

        # 2. IS vs OOS returns per window
        ax2 = fig.add_subplot(gs[1, 0])
        idx   = [w.window_num + 1 for w in wins]
        is_r  = [w.is_return * 100 for w in wins]
        oos_r = [w.oos_return * 100 for w in wins]
        x     = np.arange(len(idx))
        w     = 0.35
        ax2.bar(x - w/2, is_r,  w, label="IS return %",  color="#3B8BD4", alpha=0.8)
        ax2.bar(x + w/2, oos_r, w, label="OOS return %", color="#1D9E75", alpha=0.8)
        ax2.axhline(0, color="gray", linewidth=0.5)
        ax2.set_xticks(x); ax2.set_xticklabels([f"W{i}" for i in idx], fontsize=8)
        ax2.set_title("IS vs OOS Return per Window")
        ax2.set_ylabel("Ann. Return %")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.2)

        # 3. IS vs OOS Sharpe
        ax3 = fig.add_subplot(gs[1, 1])
        is_s  = [w.is_sharpe  for w in wins]
        oos_s = [w.oos_sharpe for w in wins]
        ax3.bar(x - w/2, is_s,  w, label="IS Sharpe",  color="#534AB7", alpha=0.8)
        ax3.bar(x + w/2, oos_s, w, label="OOS Sharpe", color="#0F6E56", alpha=0.8)
        ax3.axhline(0, color="gray", linewidth=0.5)
        ax3.set_xticks(x); ax3.set_xticklabels([f"W{i}" for i in idx], fontsize=8)
        ax3.set_title("IS vs OOS Sharpe per Window")
        ax3.legend(fontsize=8)
        ax3.grid(True, alpha=0.2)

        plt.suptitle(
            f"Walk-Forward Test — {self.bt_config.symbol}  |  "
            f"{len(wins)} windows  |  WFE {results.get('wfe', 0):.3f}",
            fontsize=13, fontweight="500"
        )
        plt.savefig("/tmp/walkforward_result.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Chart saved to /tmp/walkforward_result.png")
