"""
Walk-Forward Tester — Fixed
=============================
Fix: df_is und df_oos als .copy() → kein DataFrame Mutation Bug.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from itertools import product
from backtesting.engine import Engine, EngineConfig
from strategies.base import BaseStrategy


def _combos(grid: dict) -> list[dict]:
    keys = list(grid.keys())
    vals = list(grid.values())
    return [dict(zip(keys, c)) for c in product(*vals)]


class WalkForward:

    def __init__(
        self,
        strategy_cls,
        param_grid:    dict,
        engine_cfg:    EngineConfig,
        is_bars:       int  = 8736,
        oos_bars:      int  = 2912,
        step_bars:     int  = 0,
        min_is_trades: int  = 5,
        is_anchored:   bool = False,
    ):
        self.strategy_cls  = strategy_cls
        self.param_grid    = param_grid
        self.engine_cfg    = engine_cfg
        self.is_bars       = is_bars
        self.oos_bars      = oos_bars
        self.step_bars     = step_bars or oos_bars
        self.min_is_trades = min_is_trades
        self.is_anchored   = is_anchored

    def _run_once(self, df_slice: pd.DataFrame, params: dict) -> dict | None:
        try:
            strategy = self.strategy_cls(**params)
            engine   = Engine(strategy, self.engine_cfg)
            return engine.run(df_slice)
        except Exception:
            return None

    def run(self, df: pd.DataFrame, verbose: bool = True) -> dict:
        combos  = _combos(self.param_grid)
        n       = len(df)
        windows = []
        pos     = self.is_bars

        while pos + self.oos_bars <= n:
            is_start = 0 if self.is_anchored else pos - self.is_bars

            # FIX: Deep Copy — verhindert DataFrame Mutation zwischen Runs
            df_is  = df.iloc[is_start:pos].copy()
            df_oos = df.iloc[pos:pos + self.oos_bars].copy()

            # IS Optimierung
            best_score  = -np.inf
            best_params = None

            for params in combos:
                r = self._run_once(df_is, params)
                if not r or "error" in r:
                    continue
                if r["total_trades"] < self.min_is_trades:
                    continue
                score = r["sharpe_ratio"] * np.sqrt(r["total_trades"])
                if score > best_score:
                    best_score  = score
                    best_params = params

            if best_params is None:
                if verbose:
                    print(f"  [{df.index[pos].date()}] Kein IS-Param")
                pos += self.step_bars
                continue

            # OOS Validierung
            r_oos = self._run_once(df_oos, best_params)
            if r_oos and "error" not in r_oos:
                ret = float(r_oos["total_pnl_pct"].strip("%")) / 100
                dd  = float(r_oos["max_drawdown"].strip("%")) / 100
                windows.append({
                    "oos_start":  df.index[pos].date(),
                    "oos_return": ret,
                    "oos_dd":     dd,
                    "oos_trades": r_oos["total_trades"],
                    "params":     best_params,
                })
                if verbose:
                    print(f"  OOS {df.index[pos].date()} → "
                          f"{ret:+.2%}  DD {dd:.2%}  "
                          f"Trades {r_oos['total_trades']}  {best_params}")

            pos += self.step_bars

        if not windows:
            return {"error": "Keine validen Fenster"}

        total_ret    = sum(w["oos_return"] for w in windows)
        avg_dd       = np.mean([abs(w["oos_dd"]) for w in windows])
        total_trades = sum(w["oos_trades"] for w in windows)

        r_full = self._run_once(df.copy(), combos[0])
        is_ret = (float(r_full["total_pnl_pct"].strip("%")) / 100
                  if r_full and "error" not in r_full else 0.01)
        wfe = round(total_ret / is_ret, 3) if is_ret != 0 else 0.0

        verdict = ("✅ PASS"       if wfe >= 0.6 and total_ret > 0
                   else "🟡 BORDERLINE" if wfe >= 0.3 and total_ret > 0
                   else "❌ FAILED")

        return {
            "windows":          len(windows),
            "wfe":              wfe,
            "total_oos_return": f"{total_ret:+.2%}",
            "avg_oos_dd":       f"{avg_dd:.2%}",
            "total_oos_trades": total_trades,
            "verdict":          verdict,
        }
