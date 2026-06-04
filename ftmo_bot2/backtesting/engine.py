"""
Backtesting Engine — Production Grade
=======================================
Fixes:
1. strategy.reset() nach jedem Trade → kein Ghost-Position State
2. Asset-spezifisches Lot-Sizing (Gold vs Index)
3. Next-Bar Execution (Signal Bar i → Order Bar i+1 Open)
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from strategies.base import BaseStrategy


@dataclass
class Trade:
    entry_bar:   int
    direction:   str
    entry_price: float
    sl:          float
    tp:          float
    lots:        float
    exit_bar:    int   = -1
    exit_price:  float = 0.0
    pnl:         float = 0.0
    reason:      str   = ""


@dataclass
class EngineConfig:
    initial_balance: float = 100_000.0
    risk_per_trade:  float = 0.005       # 0.5% Equity
    pip_value:       float = 1.0         # Instrument-spezifisch
    spread_pips:     float = 0.5
    slippage_pips:   float = 1.0
    max_daily_dd:    float = 0.045       # -4.5% → Stop
    max_total_dd:    float = 0.09        # -9%   → Stop
    is_gold:         bool  = False       # Gold: sl_dist * 100


class Engine:

    def __init__(self, strategy: BaseStrategy, config: EngineConfig):
        self.strategy = strategy
        self.cfg      = config

    def _calc_lots(self, equity: float, sl_dist: float) -> float:
        """Asset-spezifisches Lot-Sizing."""
        if sl_dist <= 0:
            return 0.01
        risk_amt = equity * self.cfg.risk_per_trade
        if self.cfg.is_gold:
            lots = risk_amt / (sl_dist * 100.0)
        else:
            lots = risk_amt / (sl_dist * self.cfg.pip_value)
        return round(max(0.01, min(lots, 50.0)), 2)

    def run(self, df: pd.DataFrame) -> dict:
        cfg      = self.cfg
        equity   = cfg.initial_balance
        peak_eq  = equity
        trades   = []
        eq_curve = [equity]

        pending   = None
        open_trade: Trade | None = None
        daily_eq  = equity
        cur_day   = None

        for i in range(len(df)):
            row  = df.iloc[i]
            ts   = df.index[i]
            day  = ts.date() if hasattr(ts, "date") else ts

            if day != cur_day:
                cur_day  = day
                daily_eq = equity

            high  = float(row["High"])
            low   = float(row["Low"])
            open_ = float(row["Open"])

            # Next-Bar Execution
            if pending and open_trade is None:
                sig     = pending; pending = None
                friction = (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_value
                entry   = open_ + friction if sig == "buy" else open_ - friction
                sl      = self.strategy._sl
                tp      = self.strategy._tp
                sl_dist = abs(entry - sl)

                daily_dd = (equity - daily_eq) / cfg.initial_balance
                total_dd = (equity - peak_eq)  / cfg.initial_balance

                if (sl_dist > 0
                        and daily_dd > -cfg.max_daily_dd
                        and total_dd > -cfg.max_total_dd):
                    lots = self._calc_lots(equity, sl_dist)
                    open_trade = Trade(
                        entry_bar=i, direction=sig,
                        entry_price=entry, sl=sl, tp=tp, lots=lots,
                    )

            # SL/TP Exit
            if open_trade is not None:
                t = open_trade
                hit_sl = (t.direction=="buy" and low<=t.sl) or \
                         (t.direction=="sell" and high>=t.sl)
                hit_tp = (t.direction=="buy" and high>=t.tp) or \
                         (t.direction=="sell" and low<=t.tp)

                if hit_sl or hit_tp:
                    ep = t.tp if hit_tp else t.sl
                    pnl = ((ep - t.entry_price) * t.lots * cfg.pip_value
                           if t.direction == "buy"
                           else (t.entry_price - ep) * t.lots * cfg.pip_value)
                    t.exit_bar = i; t.exit_price = ep
                    t.pnl = pnl; t.reason = "tp" if hit_tp else "sl"
                    equity += pnl
                    peak_eq = max(peak_eq, equity)
                    eq_curve.append(equity)
                    trades.append(t)

                    # FIX: Strategy State Reset vom Engine aus
                    self.strategy.reset()
                    open_trade = None

            # Signal auf geschlossenem Bar
            if open_trade is None:
                sig = self.strategy.generate_signal(df, i)
                if sig in ("buy", "sell"):
                    pending = sig

        return self._summary(trades, eq_curve, cfg.initial_balance)

    def _summary(self, trades, eq_curve, initial):
        n = len(trades)
        if n == 0:
            return {"error": "no trades"}
        pnl  = sum(t.pnl for t in trades)
        wins = sum(1 for t in trades if t.pnl > 0)
        eq   = np.array([initial] + eq_curve)
        dd   = (eq - np.maximum.accumulate(eq)) / initial * 100
        ret  = np.diff(eq) / eq[:-1]
        sh   = ret.mean()/ret.std()*np.sqrt(252) if ret.std()>0 else 0.0
        return {
            "total_trades":  n,
            "win_rate":      f"{wins/n*100:.1f}%",
            "total_pnl_pct": f"{pnl/initial*100:+.2f}%",
            "max_drawdown":  f"{dd.min():.2f}%",
            "sharpe_ratio":  round(sh, 2),
            "trades":        trades,
            "equity_curve":  eq.tolist(),
        }
