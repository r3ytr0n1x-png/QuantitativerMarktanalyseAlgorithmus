"""
Backtesting Engine
==================
Event-driven backtester that integrates:
  - Strategy signals (any callable that returns buy/sell/flat)
  - FTMO Rule Guard (daily loss, max DD, profit target, news blackout)
  - Almanac seasonal bias filter (optional position sizing boost/reduction)
  - Realistic simulation: slippage, spread, commission

Usage
-----
    from backtesting.engine import Backtester
    from strategies.breakout_retest import BreakoutRetestStrategy

    bt = Backtester(
        symbol="NAS100",
        start="2022-01-01",
        end="2024-12-31",
        initial_balance=100_000,
        strategy=BreakoutRetestStrategy(),
    )
    results = bt.run()
    bt.plot()
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Callable
from datetime import datetime

from data.fetcher import fetch_ohlcv, add_basic_indicators
from risk.ftmo_guard import FTMOState, FTMOConfig, FTMOViolationError
from strategies.almanac_signals import almanac_bias_score, best_six_months_signal


# ---------------------------------------------------------------------------
# Trade record
# ---------------------------------------------------------------------------

@dataclass
class Trade:
    entry_time:   pd.Timestamp
    exit_time:    Optional[pd.Timestamp] = None
    direction:    str  = "buy"          # "buy" | "sell"
    entry_price:  float = 0.0
    exit_price:   float = 0.0
    stop_loss:    float = 0.0
    take_profit:  float = 0.0
    take_profit2: float = 0.0           # TP2 fuer restliche 25% (Partial Close)
    lot_size:     float = 0.01
    lot_size_remaining: float = 0.0    # Lots nach TP1 (25% der Original-Position)
    pnl:          float = 0.0
    pnl_pct:      float = 0.0
    exit_reason:  str  = ""             # "tp", "tp1", "tp2", "sl", "signal", "eod", "ftmo_guard"
    almanac_score: int = 0
    tp1_hit:      bool = False          # TP1 bereits getroffen?


# ---------------------------------------------------------------------------
# Backtester
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    symbol:          str   = "NAS100"
    start:           str   = "2022-01-01"
    end:             str   = "2024-12-31"
    interval:        str   = "1d"
    initial_balance: float = 100_000.0

    # Simulation costs
    spread_pips:    float = 1.0          # typical NAS100 spread
    commission_usd: float = 3.5          # per round-trip per lot
    slippage_pips:  float = 0.5          # market order slippage

    # Position sizing
    risk_per_trade_pct: float = 0.01     # 1% per trade (FTMO safe)
    pip_value_usd:      float = 10.0     # USD per pip per standard lot

    # Almanac filter
    use_almanac_filter:   bool  = True
    almanac_min_score:    int   = 0      # only trade if almanac score >= this
    almanac_size_boost:   float = 1.25   # multiply lot size when score >= +3
    almanac_size_reduce:  float = 0.5    # multiply lot size when score <= -1

    # Mean Reversion mode
    mean_reversion_mode:  bool  = False
    mr_sl_atr_mult:       float = 2.0   # SL = entry ± atr * mr_sl_atr_mult
    mr_tp_atr_mult:       float = 1.2   # TP = entry ± atr * mr_tp_atr_mult
    mr_min_rr:            float = 1.5   # lower RR acceptable in MR mode

    # FTMO config
    ftmo: FTMOConfig = field(default_factory=FTMOConfig)


class Backtester:
    def __init__(
        self,
        strategy: "BaseStrategy",
        config: Optional[BacktestConfig] = None,
        df: Optional[pd.DataFrame] = None,
    ):
        self.strategy = strategy
        self.config   = config or BacktestConfig()
        self.ftmo     = FTMOState(config=self.config.ftmo)

        # Load data
        if df is not None:
            self.df = df
        else:
            raw = fetch_ohlcv(
                self.config.symbol,
                start=self.config.start,
                end=self.config.end,
                interval=self.config.interval,
            )
            self.df = add_basic_indicators(raw)

        self.trades:   list[Trade] = []
        self.equity_curve: list[float] = []
        self._open_trade: Optional[Trade] = None

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self) -> dict:
        """Run the backtest. Returns summary dict."""
        self.ftmo = FTMOState(config=self.config.ftmo)
        self.trades = []
        self.equity_curve = []
        self._open_trade = None

        df = self.df.copy()

        for i in range(len(df)):
            row   = df.iloc[i]
            ts    = df.index[i]
            close = float(row["Close"])
            high  = float(row["High"])
            low   = float(row["Low"])

            # Update FTMO day
            self.ftmo.update_day(ts.date())
            self.equity_curve.append(self.ftmo.current_equity)

            # --- Manage open trade ---
            if self._open_trade is not None:
                closed = self._check_exit(self._open_trade, high, low, close, ts)
                if closed:
                    self._open_trade = None

            # --- Look for new signal ---
            if self._open_trade is None and not self.ftmo.challenge_failed:
                if self.ftmo.daily_loss_remaining > 0 and self.ftmo.drawdown_remaining > 0:
                    signal = self.strategy.generate_signal(df, i)
                    if signal in ("buy", "sell"):
                        self._try_open_trade(signal, row, ts, df)

        # Close any open trade at end
        if self._open_trade is not None:
            last_close = float(df["Close"].iloc[-1])
            self._close_trade(self._open_trade, last_close, df.index[-1], "eod")
            self._open_trade = None

        return self._summarise()

    # ------------------------------------------------------------------
    # Trade management helpers
    # ------------------------------------------------------------------

    def _try_open_trade(
        self,
        direction: str,
        row: pd.Series,
        ts: pd.Timestamp,
        df: pd.DataFrame,
    ) -> None:
        atr = float(row.get("ATR14", row["Close"] * 0.01))
        entry = float(row["Close"])

        # SL/TP: Strategy-Werte nutzen wenn vorhanden (z.B. ATR Cap)
        # Sonst Engine-Defaults
        if hasattr(self.strategy, "_sl") and self.strategy._sl != 0.0:
            # Strategy hat SL/TP bereits berechnet (inkl. ATR Cap)
            sl = self.strategy._sl
            tp = self.strategy._tp1  # TP1 als primaeres TP
        elif self.config.mean_reversion_mode:
            sl_distance = atr * self.config.mr_sl_atr_mult
            tp_distance = atr * self.config.mr_tp_atr_mult
            sl = entry - sl_distance if direction == "buy" else entry + sl_distance
            tp = entry + tp_distance if direction == "buy" else entry - tp_distance
        else:
            sl_distance = atr * 1.5
            tp_distance = sl_distance * self.config.ftmo.min_rr_ratio
            sl = entry - sl_distance if direction == "buy" else entry + sl_distance
            tp = entry + tp_distance if direction == "buy" else entry - tp_distance

        # sl_distance immer aus finalem sl/entry ableiten (auch wenn Strategy sl gesetzt hat)
        sl_distance = abs(entry - sl) if sl != 0.0 else atr * 1.5

        # Position sizing - korrekt fuer XAUUSD
        # 1 Lot = 100 Oz -> Risiko = sl_distance * lots * 100
        equity   = self.ftmo.current_equity
        risk_amt = equity * self.config.risk_per_trade_pct

        sym = self.config.symbol.upper()
        is_xauusd = "XAU" in sym or "GOLD" in sym

        if is_xauusd:
            lots = risk_amt / (sl_distance * 100) if sl_distance > 0 else 0.01
        else:
            sl_pips = sl_distance / (entry / 10000) if "USD" in sym else sl_distance
            lots    = risk_amt / (sl_pips * self.config.pip_value_usd) if sl_pips > 0 else 0.01

        lots = round(max(0.01, min(lots, 50.0)), 2)

        # Almanac bias adjustment
        almanac_score = 0
        if self.config.use_almanac_filter:
            bias = almanac_bias_score(df, ts.date())
            almanac_score = bias["total_score"]

            if almanac_score < self.config.almanac_min_score:
                return   # almanac says don't trade

            if almanac_score >= 3:
                lots = round(lots * self.config.almanac_size_boost, 2)
            elif almanac_score <= -1:
                lots = round(lots * self.config.almanac_size_reduce, 2)

        # Adjust min RR for mean reversion mode
        orig_min_rr = self.config.ftmo.min_rr_ratio
        if self.config.mean_reversion_mode:
            self.config.ftmo.min_rr_ratio = self.config.mr_min_rr

        # FTMO pre-trade check
        try:
            check = self.ftmo.check_order(
                entry_price=entry,
                stop_loss=sl,
                take_profit=tp,
                lot_size=lots,
                direction=direction,
                trade_datetime=ts.to_pydatetime(),
            )
        except FTMOViolationError:
            return

        if self.config.mean_reversion_mode:
            self.config.ftmo.min_rr_ratio = orig_min_rr

        if not check["approved"]:
            return

        lots = check["recommended_lots"]

        # Apply spread/slippage
        if direction == "buy":
            entry += (self.config.spread_pips + self.config.slippage_pips) * 0.0001
        else:
            entry -= (self.config.spread_pips + self.config.slippage_pips) * 0.0001

        # TP2 aus Strategy lesen wenn partial close konfiguriert
        tp2 = 0.0
        if hasattr(self.strategy, "_tp2") and self.strategy._tp2 != 0.0:
            tp2 = self.strategy._tp2

        self._open_trade = Trade(
            entry_time=ts,
            direction=direction,
            entry_price=entry,
            stop_loss=sl,
            take_profit=tp,
            take_profit2=tp2,
            lot_size=lots,
            lot_size_remaining=max(0.01, round(lots * 0.25, 2)),  # 25% fuer TP2 (min 0.01)
            almanac_score=almanac_score,
        )

    def _check_exit(
        self, trade: Trade, high: float, low: float, close: float, ts: pd.Timestamp
    ) -> bool:
        """
        Check if SL, TP1 oder TP2 getroffen wurde.
        Partial Close: Bei TP1 -> 75% schliessen, SL auf Entry, 25% weiterfuehren.
        Returns True wenn Position komplett geschlossen.
        """
        if trade.direction == "buy":
            # SL getroffen
            if low <= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, ts, "sl")
                return True

            # TP1 getroffen (nur wenn TP2 gesetzt und TP1 noch nicht hit)
            if trade.take_profit2 > 0 and not trade.tp1_hit:
                if high >= trade.take_profit:
                    # 75% der Position schliessen
                    lots_tp1 = max(0.01, round(trade.lot_size * 0.75, 2))
                    self._close_partial(trade, trade.take_profit, ts, "tp1", lots_tp1)
                    # SL auf Entry ziehen (Break-Even)
                    entry_price     = trade.entry_price
                    trade.stop_loss = entry_price
                    trade.tp1_hit   = True
                    # Strategy informieren dass TP1 hit und SL auf Entry liegt
                    if hasattr(self.strategy, "_tp1_hit"):
                        self.strategy._tp1_hit = True
                    if hasattr(self.strategy, "_sl"):
                        self.strategy._sl = entry_price
                    # Position laeuft mit 25% weiter -> nicht geschlossen
                    return False

            # Nach TP1: TP2 oder SL (Break-Even) pruefen
            if trade.tp1_hit:
                if low <= trade.stop_loss:   # Break-Even Stop
                    self._close_trade(trade, trade.stop_loss, ts, "be", use_remaining=True)
                    return True
                if high >= trade.take_profit2:
                    self._close_trade(trade, trade.take_profit2, ts, "tp2", use_remaining=True)
                    return True

            # Kein TP2: normales TP
            elif not trade.tp1_hit:
                if high >= trade.take_profit:
                    self._close_trade(trade, trade.take_profit, ts, "tp")
                    return True

        else:  # sell
            if high >= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, ts, "sl")
                return True

            if trade.take_profit2 > 0 and not trade.tp1_hit:
                if low <= trade.take_profit:
                    lots_tp1 = max(0.01, round(trade.lot_size * 0.75, 2))
                    self._close_partial(trade, trade.take_profit, ts, "tp1", lots_tp1)
                    entry_price     = trade.entry_price
                    trade.stop_loss = entry_price
                    trade.tp1_hit   = True
                    if hasattr(self.strategy, "_tp1_hit"):
                        self.strategy._tp1_hit = True
                    if hasattr(self.strategy, "_sl"):
                        self.strategy._sl = entry_price
                    return False

            if trade.tp1_hit:
                if high >= trade.stop_loss:
                    self._close_trade(trade, trade.stop_loss, ts, "be", use_remaining=True)
                    return True
                if low <= trade.take_profit2:
                    self._close_trade(trade, trade.take_profit2, ts, "tp2", use_remaining=True)
                    return True

            elif not trade.tp1_hit:
                if low <= trade.take_profit:
                    self._close_trade(trade, trade.take_profit, ts, "tp")
                    return True

        return False

    def _calc_pnl(self, trade: Trade, exit_price: float, lots: float) -> float:
        """Berechnet PnL fuer eine gegebene Lot-Groesse."""
        sym       = self.config.symbol.upper()
        is_forex  = (len(sym) == 6 and not any(x in sym for x in ["NAS","DAX","SP5","DOW"]))
        is_xauusd = "XAU" in sym or "GOLD" in sym

        if trade.direction == "buy":
            price_move = exit_price - trade.entry_price
        else:
            price_move = trade.entry_price - exit_price

        if is_xauusd:
            # XAUUSD: 1 Lot = 100 Oz, PnL = price_move * lots * 100
            pnl = price_move * lots * 100
        elif is_forex:
            pips = price_move / 0.0001
            pnl  = pips * self.config.pip_value_usd * lots
        else:
            # Indices/Commodities
            pnl = price_move * lots * self.config.pip_value_usd

        return pnl

    def _close_partial(
        self, trade: Trade, exit_price: float, ts: pd.Timestamp,
        reason: str, lots: float
    ) -> None:
        """Schliesst einen Teil der Position (z.B. 75% bei TP1)."""
        pnl = self._calc_pnl(trade, exit_price, lots) - self.config.commission_usd * 0.75

        # Partial trade als separaten Record speichern
        partial = Trade(
            entry_time   = trade.entry_time,
            exit_time    = ts,
            direction    = trade.direction,
            entry_price  = trade.entry_price,
            exit_price   = exit_price,
            stop_loss    = trade.stop_loss,
            take_profit  = trade.take_profit,
            lot_size     = lots,
            pnl          = round(pnl, 2),
            pnl_pct      = pnl / self.config.initial_balance,
            exit_reason  = reason,
            almanac_score= trade.almanac_score,
        )

        try:
            self.ftmo.record_trade(pnl, ts.date())
        except FTMOViolationError:
            pass

        self.trades.append(partial)
        # Originaler Trade bleibt offen mit reduzierter Lot-Groesse (25%)
        trade.lot_size = trade.lot_size_remaining

    def _close_trade(
        self, trade: Trade, exit_price: float, ts: pd.Timestamp,
        reason: str, use_remaining: bool = False
    ) -> None:
        """Schliesst die gesamte (oder verbleibende) Position."""
        lots = trade.lot_size_remaining if use_remaining and trade.tp1_hit else trade.lot_size
        pnl  = self._calc_pnl(trade, exit_price, lots)
        comm = self.config.commission_usd * (0.25 if use_remaining and trade.tp1_hit else 1.0)
        pnl -= comm

        trade.exit_time   = ts
        trade.exit_price  = exit_price
        trade.exit_reason = reason
        trade.pnl         = round(pnl, 2)
        trade.pnl_pct     = pnl / self.config.initial_balance

        try:
            self.ftmo.record_trade(pnl, ts.date())
        except FTMOViolationError:
            pass

        self.trades.append(trade)

    # ------------------------------------------------------------------
    # Summary statistics
    # ------------------------------------------------------------------

    def _summarise(self) -> dict:
        if not self.trades:
            return {"error": "No trades executed."}

        df_t = pd.DataFrame([{
            "entry":        t.entry_time,
            "exit":         t.exit_time,
            "direction":    t.direction,
            "entry_price":  t.entry_price,
            "exit_price":   t.exit_price,
            "pnl":          t.pnl,
            "pnl_pct":      t.pnl_pct,
            "exit_reason":  t.exit_reason,
            "lot_size":     t.lot_size,
            "almanac_score": t.almanac_score,
        } for t in self.trades])

        wins  = df_t[df_t["pnl"] > 0]
        losses = df_t[df_t["pnl"] <= 0]

        equity = pd.Series(self.equity_curve)
        peak   = equity.cummax()
        dd     = (equity - peak) / self.config.initial_balance
        max_dd = dd.min()

        total_pnl  = df_t["pnl"].sum()
        win_rate   = len(wins) / len(df_t)
        avg_win    = wins["pnl"].mean() if len(wins) else 0
        avg_loss   = losses["pnl"].mean() if len(losses) else 0
        profit_factor = abs(wins["pnl"].sum() / losses["pnl"].sum()) if len(losses) > 0 else float("inf")

        # Sharpe (annualised, daily returns)
        daily_ret = equity.pct_change().dropna()
        sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() > 0 else 0

        summary = {
            "symbol":          self.config.symbol,
            "period":          f"{self.config.start} -> {self.config.end}",
            "total_trades":    len(df_t),
            "winning_trades":  len(wins),
            "losing_trades":   len(losses),
            "win_rate":        f"{win_rate:.1%}",
            "total_pnl_usd":   round(total_pnl, 2),
            "total_pnl_pct":   f"{total_pnl/self.config.initial_balance:.2%}",
            "avg_win_usd":     round(avg_win, 2),
            "avg_loss_usd":    round(avg_loss, 2),
            "profit_factor":   round(profit_factor, 2),
            "max_drawdown":    f"{max_dd:.2%}",
            "sharpe_ratio":    round(sharpe, 2),
            "ftmo_passed":     self.ftmo.challenge_passed,
            "ftmo_failed":     self.ftmo.challenge_failed,
            "trade_days":      len(self.ftmo.trade_days),
            "tp_exits":        len(df_t[df_t["exit_reason"] == "tp"]),
            "tp1_exits":       len(df_t[df_t["exit_reason"] == "tp1"]),
            "tp2_exits":       len(df_t[df_t["exit_reason"] == "tp2"]),
            "be_exits":        len(df_t[df_t["exit_reason"] == "be"]),
            "tp1_hit_total":   len(df_t[df_t["exit_reason"].isin(["tp1","tp2","be"])]),
            "eod_exits":       len(df_t[df_t["exit_reason"] == "eod"]),
            "sl_exits":        len(df_t[df_t["exit_reason"] == "sl"]),
            "trades_df":       df_t,
            "equity_curve":    equity,
        }

        return summary

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------

    def plot(self, results: Optional[dict] = None) -> None:
        """Plot equity curve + drawdown + trade markers."""
        try:
            import matplotlib.pyplot as plt
            import matplotlib.gridspec as gridspec
        except ImportError:
            print("matplotlib not installed - run: pip install matplotlib")
            return

        if results is None:
            results = self._summarise()

        eq  = results["equity_curve"]
        dft = results["trades_df"]

        fig = plt.figure(figsize=(14, 8))
        gs  = gridspec.GridSpec(3, 1, height_ratios=[3, 1, 1], hspace=0.35)

        # --- Equity curve ---
        ax1 = fig.add_subplot(gs[0])
        ax1.plot(eq.values, color="#3B8BD4", linewidth=1.5, label="Equity")
        ax1.axhline(self.config.initial_balance, color="gray", linestyle="--", alpha=0.5, label="Initial balance")
        ax1.axhline(self.config.initial_balance * 1.10, color="#1D9E75", linestyle=":", alpha=0.7, label="FTMO +10% target")
        ax1.axhline(self.config.initial_balance * 0.90, color="#E24B4A", linestyle=":", alpha=0.7, label="FTMO -10% limit")
        ax1.set_title(f"{self.config.symbol} - Equity Curve  |  PnL: {results['total_pnl_pct']}  |  Sharpe: {results['sharpe_ratio']}")
        ax1.legend(fontsize=8, loc="upper left")
        ax1.set_ylabel("USD")
        ax1.grid(True, alpha=0.2)

        # --- Win/Loss bar ---
        ax2 = fig.add_subplot(gs[1])
        colors = ["#1D9E75" if p > 0 else "#E24B4A" for p in dft["pnl"]]
        ax2.bar(range(len(dft)), dft["pnl"].values, color=colors, alpha=0.8)
        ax2.axhline(0, color="gray", linewidth=0.5)
        ax2.set_title(f"Trade PnL  |  Win rate: {results['win_rate']}  |  PF: {results['profit_factor']}")
        ax2.set_ylabel("USD / trade")
        ax2.grid(True, alpha=0.2)

        # --- Drawdown ---
        peak = eq.cummax()
        dd   = (eq - peak) / self.config.initial_balance * 100
        ax3  = fig.add_subplot(gs[2])
        ax3.fill_between(range(len(dd)), dd.values, 0, alpha=0.6, color="#E24B4A")
        ax3.axhline(-4, color="orange", linestyle="--", alpha=0.7, label="Bot -4% buffer")
        ax3.axhline(-10, color="red", linestyle="--", alpha=0.9, label="FTMO -10% limit")
        ax3.set_title(f"Drawdown  |  Max DD: {results['max_drawdown']}")
        ax3.legend(fontsize=8, loc="lower left")
        ax3.set_ylabel("DD %")
        ax3.grid(True, alpha=0.2)

        plt.tight_layout()
        plt.savefig("/tmp/backtest_result.png", dpi=150, bbox_inches="tight")
        plt.show()
        print("Chart saved to /tmp/backtest_result.png")
