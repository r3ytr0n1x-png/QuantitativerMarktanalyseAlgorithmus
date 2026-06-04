"""
Backtesting Engine
===================
Production-grade backtesting with realistic execution simulation.

Key features:
- Next-Bar Execution: signal on bar i fires at open of bar i+1
- Equity-based position sizing (not static balance)
- Spread + slippage penalty on every trade
- FTMO risk guard: hard daily and total drawdown limits
- Unified exit state: engine calls strategy.reset() after each trade
- Asset-specific lot sizing for Gold vs Indices
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from strategies.base import BaseStrategy


@dataclass
class Trade:
    entry_bar:   int
    direction:   str       # "buy" or "sell"
    entry_price: float
    sl:          float
    tp:          float
    lots:        float
    exit_bar:    int   = -1
    exit_price:  float = 0.0
    pnl:         float = 0.0
    reason:      str   = ""   # "tp" or "sl"


@dataclass
class EngineConfig:
    initial_balance: float = 100_000.0
    risk_per_trade:  float = 0.005      # 0.5% of equity per trade
    pip_value:       float = 1.0        # USD per pip per lot
    spread_pips:     float = 0.5        # Spread penalty on entry
    slippage_pips:   float = 1.0        # Slippage penalty on entry
    max_daily_dd:    float = 0.045      # -4.5% daily → stop (FTMO limit: -5%)
    max_total_dd:    float = 0.09       # -9.0% total → stop (FTMO limit: -10%)
    is_gold:         bool  = False      # Gold uses sl_dist * 100 contract spec


class Engine:
    """
    Backtesting engine with next-bar execution.

    Signal generated on closed bar i.
    Order executes at open of bar i+1 plus friction.
    Exit evaluated bar-by-bar via High/Low against SL/TP.
    """

    def __init__(self, strategy: BaseStrategy, config: EngineConfig):
        self.strategy = strategy
        self.cfg      = config

    def _calc_lots(self, equity: float, sl_dist: float) -> float:
        """
        Asset-specific lot sizing based on current equity.

        Gold:    risk_amt / (sl_dist * 100)   — standard 100oz contract
        Indices: risk_amt / (sl_dist * pip_value)
        """
        if sl_dist <= 0:
            return 0.01
        risk_amt = equity * self.cfg.risk_per_trade
        if self.cfg.is_gold:
            lots = risk_amt / (sl_dist * 100.0)
        else:
            lots = risk_amt / (sl_dist * self.cfg.pip_value)
        return round(max(0.01, min(lots, 50.0)), 2)

    def run(self, df: pd.DataFrame) -> dict:
        cfg       = self.cfg
        equity    = cfg.initial_balance
        peak_eq   = equity
        trades    = []
        eq_curve  = [equity]
        pending   = None
        open_trade: Trade | None = None
        daily_eq  = equity
        cur_day   = None

        for i in range(len(df)):
            row  = df.iloc[i]
            ts   = df.index[i]
            day  = ts.date() if hasattr(ts, "date") else ts
            high = float(row["High"])
            low  = float(row["Low"])
            op   = float(row["Open"])

            # Daily equity reset for drawdown tracking
            if day != cur_day:
                cur_day  = day
                daily_eq = equity

            # ── Next-Bar Execution ────────────────────────────────────
            if pending and open_trade is None:
                sig      = pending
                pending  = None
                friction = (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_value
                entry    = op + friction if sig == "buy" else op - friction
                sl       = self.strategy._sl
                tp       = self.strategy._tp
                sl_dist  = abs(entry - sl)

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

            # ── SL / TP Exit ──────────────────────────────────────────
            if open_trade is not None:
                t      = open_trade
                hit_sl = (t.direction == "buy"  and low  <= t.sl) or \
                         (t.direction == "sell" and high >= t.sl)
                hit_tp = (t.direction == "buy"  and high >= t.tp) or \
                         (t.direction == "sell" and low  <= t.tp)

                if hit_sl or hit_tp:
                    ep  = t.tp if hit_tp else t.sl
                    pnl = ((ep - t.entry_price) * t.lots * cfg.pip_value
                           if t.direction == "buy"
                           else (t.entry_price - ep) * t.lots * cfg.pip_value)

                    t.exit_bar = i; t.exit_price = ep
                    t.pnl = pnl;   t.reason = "tp" if hit_tp else "sl"

                    equity  += pnl
                    peak_eq  = max(peak_eq, equity)
                    eq_curve.append(equity)
                    trades.append(t)

                    # Unified exit: engine resets strategy state
                    self.strategy.reset()
                    open_trade = None

            # ── Generate signal on closed bar ─────────────────────────
            if open_trade is None:
                sig = self.strategy.generate_signal(df, i)
                if sig in ("buy", "sell"):
                    pending = sig

        return self._summary(trades, eq_curve, cfg.initial_balance)

    def _summary(self, trades: list[Trade],
                 eq_curve: list[float], initial: float) -> dict:
        n = len(trades)
        if n == 0:
            return {"error": "no trades"}

        pnl  = sum(t.pnl for t in trades)
        wins = sum(1 for t in trades if t.pnl > 0)
        eq   = np.array([initial] + eq_curve)
        dd   = (eq - np.maximum.accumulate(eq)) / initial * 100
        ret  = np.diff(eq) / eq[:-1]
        sh   = ret.mean() / ret.std() * np.sqrt(252) if ret.std() > 0 else 0.0

        return {
            "total_trades":  n,
            "win_rate":      f"{wins / n * 100:.1f}%",
            "total_pnl_pct": f"{pnl / initial * 100:+.2f}%",
            "max_drawdown":  f"{dd.min():.2f}%",
            "sharpe_ratio":  round(sh, 2),
            "trades":        trades,
            "equity_curve":  eq.tolist(),
        }
