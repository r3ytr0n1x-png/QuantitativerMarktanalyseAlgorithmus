"""
Backtesting Engine
===================
Minimal, korrekt, kein Overhead.

Prinzipien:
- Next-Bar Execution: Signal auf Bar i → Order auf Bar i+1 Open
- SL/TP direkt aus Strategie (_sl, _tp)
- Position Sizing: Equity-basiert (nicht Balance)
- Spread/Slippage Penalty eingebaut
- Kein _tp1/_tp2 — ein klares Exit-Level
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from strategies.base import BaseStrategy


@dataclass
class Trade:
    entry_bar:   int
    direction:   str        # "buy" / "sell"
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
    initial_balance:  float = 100_000.0
    risk_per_trade:   float = 0.005       # 0.5% Equity pro Trade
    pip_value:        float = 1.0         # USD pro Pip pro Lot
    spread_pips:      float = 0.5         # Spread-Penalty
    slippage_pips:    float = 1.0         # Slippage-Penalty
    max_daily_dd:     float = 0.045       # -4.5% → Bot stoppt (FTMO Limit -5%)
    max_total_dd:     float = 0.09        # -9% → Bot stoppt (FTMO Limit -10%)


class Engine:
    """
    Einfacher, sauberer Backtester.
    Signal auf Bar i → Execution auf Bar i+1 Open (Next-Bar).
    """

    def __init__(self, strategy: BaseStrategy, config: EngineConfig):
        self.strategy = strategy
        self.cfg      = config

    def run(self, df: pd.DataFrame) -> dict:
        cfg      = self.cfg
        equity   = cfg.initial_balance
        peak_eq  = equity
        trades   = []
        equity_curve = [equity]

        pending_signal = None   # Signal von Bar i → ausführen auf Bar i+1
        open_trade: Trade | None = None
        daily_start_eq = equity
        current_day    = None

        for i in range(len(df)):
            row   = df.iloc[i]
            ts    = df.index[i]
            day   = ts.date() if hasattr(ts, "date") else ts

            # Tages-Reset
            if day != current_day:
                current_day    = day
                daily_start_eq = equity

            open_price = float(row["Open"])
            high       = float(row["High"])
            low        = float(row["Low"])
            close      = float(row["Close"])

            # ── Next-Bar Execution ──────────────────────────────────────
            if pending_signal and open_trade is None:
                sig = pending_signal
                pending_signal = None

                # Entry-Preis = Open des aktuellen Bars + Slippage
                friction = (cfg.spread_pips + cfg.slippage_pips) * cfg.pip_value
                entry = (open_price + friction if sig == "buy"
                         else open_price - friction)

                # SL/TP aus Strategie
                sl = self.strategy._sl
                tp = self.strategy._tp
                sl_dist = abs(entry - sl)

                if sl_dist > 0:
                    # Lot-Sizing auf Equity-Basis
                    risk_amt = equity * cfg.risk_per_trade
                    lots     = round(max(0.01,
                                        min(risk_amt / (sl_dist * cfg.pip_value),
                                            10.0)), 2)

                    # FTMO Guard
                    daily_dd = (equity - daily_start_eq) / cfg.initial_balance
                    total_dd = (equity - peak_eq) / cfg.initial_balance

                    if daily_dd <= -cfg.max_daily_dd or total_dd <= -cfg.max_total_dd:
                        pass  # Kein neuer Trade — FTMO Limit
                    else:
                        open_trade = Trade(
                            entry_bar=i, direction=sig,
                            entry_price=entry, sl=sl, tp=tp, lots=lots,
                        )

            # ── Offener Trade: SL/TP Check ─────────────────────────────
            if open_trade is not None:
                t = open_trade
                hit_sl = (t.direction == "buy"  and low  <= t.sl) or \
                         (t.direction == "sell" and high >= t.sl)
                hit_tp = (t.direction == "buy"  and high >= t.tp) or \
                         (t.direction == "sell" and low  <= t.tp)

                if hit_sl or hit_tp:
                    exit_price = t.tp if hit_tp else t.sl
                    if t.direction == "buy":
                        pnl = (exit_price - t.entry_price) * t.lots * cfg.pip_value
                    else:
                        pnl = (t.entry_price - exit_price) * t.lots * cfg.pip_value

                    t.exit_bar   = i
                    t.exit_price = exit_price
                    t.pnl        = pnl
                    t.reason     = "tp" if hit_tp else "sl"

                    equity += pnl
                    peak_eq = max(peak_eq, equity)
                    equity_curve.append(equity)
                    trades.append(t)
                    open_trade = None

            # ── Signal generieren (auf geschlossenem Bar) ───────────────
            if open_trade is None:
                sig = self.strategy.generate_signal(df, i)
                if sig in ("buy", "sell"):
                    pending_signal = sig

        return self._summary(trades, equity_curve, cfg.initial_balance)

    def _summary(self, trades: list[Trade], equity_curve: list[float],
                 initial: float) -> dict:
        n = len(trades)
        if n == 0:
            return {"error": "no trades"}

        pnl   = sum(t.pnl for t in trades)
        wins  = sum(1 for t in trades if t.pnl > 0)
        eq    = np.array([initial] + equity_curve)
        dd    = (eq - np.maximum.accumulate(eq)) / initial * 100
        rets  = np.diff(eq) / eq[:-1]
        sharp = (rets.mean() / rets.std() * np.sqrt(252)
                 if rets.std() > 0 else 0.0)

        return {
            "total_trades":  n,
            "win_rate":      f"{wins/n*100:.1f}%",
            "total_pnl_pct": f"{pnl/initial*100:+.2f}%",
            "max_drawdown":  f"{dd.min():.2f}%",
            "sharpe_ratio":  round(sharp, 2),
            "trades":        trades,
            "equity_curve":  eq.tolist(),
        }
