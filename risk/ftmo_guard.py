"""
FTMO Rule Guard
===============
Hard-enforces all FTMO Challenge rules. Any strategy must pass through
this guard before placing an order. The guard also tracks daily / total
P&L and raises FTMOViolationError if a limit would be breached.

FTMO Challenge rules (Standard):
  • Daily loss limit  : -5%  of initial balance  → bot uses -4% (safety buffer)
  • Max drawdown      : -10% of initial balance  → bot uses -8%
  • Profit target     : +10% of initial balance
  • Minimum trade days: 4

Scaling rules:
  • Risk per trade  : 1% of current equity (hard max 2%)
  • Min RR ratio    : 1:3 (sl / tp)
  • News blackout   : ±30 min around High-Impact events
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Optional
import pandas as pd


class FTMOViolationError(Exception):
    """Raised when an order would breach an FTMO rule."""


@dataclass
class FTMOConfig:
    initial_balance: float = 100_000.0     # Challenge account size

    # Daily limits (as fraction of initial_balance)
    daily_loss_limit_pct:  float = -0.04   # FTMO = -5%, we use -4% buffer
    daily_loss_hard_pct:   float = -0.05   # Absolute hard stop (FTMO rule)

    # Total drawdown (as fraction of initial_balance)
    max_dd_limit_pct:      float = -0.08   # FTMO = -10%, we use -8% buffer
    max_dd_hard_pct:       float = -0.10

    # Profit target
    profit_target_pct:     float = 0.10

    # Trade rules
    min_trade_days:        int   = 4
    max_risk_per_trade_pct: float = 0.01   # 1% of current equity
    min_rr_ratio:          float = 3.0     # minimum 1:3

    # News blackout window in minutes
    news_blackout_minutes: int   = 30


@dataclass
class FTMOState:
    config: FTMOConfig = field(default_factory=FTMOConfig)

    current_equity:     float = field(init=False)
    daily_pnl:          float = 0.0
    total_pnl:          float = 0.0
    trade_days:         set   = field(default_factory=set)
    current_day:        Optional[date] = None
    trades_today:       int   = 0
    challenge_passed:   bool  = False
    challenge_failed:   bool  = False
    violation_reason:   str   = ""

    def __post_init__(self):
        self.current_equity = self.config.initial_balance

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def equity_pct_change(self) -> float:
        return (self.current_equity - self.config.initial_balance) / self.config.initial_balance

    @property
    def daily_loss_remaining(self) -> float:
        """How much more we can lose today (positive = room left)."""
        daily_limit = self.config.initial_balance * self.config.daily_loss_limit_pct
        return self.daily_pnl - daily_limit   # positive means we have headroom

    @property
    def drawdown_remaining(self) -> float:
        """Remaining drawdown allowance (positive = room left)."""
        max_dd = self.config.initial_balance * self.config.max_dd_limit_pct
        return self.total_pnl - max_dd

    @property
    def profit_needed(self) -> float:
        target = self.config.initial_balance * self.config.profit_target_pct
        return max(0.0, target - self.total_pnl)

    # ------------------------------------------------------------------
    # Day management
    # ------------------------------------------------------------------

    def update_day(self, today: date) -> None:
        if self.current_day != today:
            self.current_day = today
            self.daily_pnl   = 0.0
            self.trades_today = 0

    def record_trade(self, pnl: float, trade_date: date) -> None:
        """Call after a trade closes to update state."""
        self.update_day(trade_date)
        self.daily_pnl    += pnl
        self.total_pnl    += pnl
        self.current_equity = self.config.initial_balance + self.total_pnl
        self.trade_days.add(trade_date)
        self.trades_today += 1
        self._check_limits()

    def _check_limits(self) -> None:
        ib = self.config.initial_balance

        # Daily loss hard stop
        if self.daily_pnl / ib <= self.config.daily_loss_hard_pct:
            self.challenge_failed = True
            self.violation_reason = (
                f"Daily loss limit breached: {self.daily_pnl/ib:.2%} "
                f"(limit {self.config.daily_loss_hard_pct:.2%})"
            )
            raise FTMOViolationError(self.violation_reason)

        # Total drawdown hard stop
        if self.total_pnl / ib <= self.config.max_dd_hard_pct:
            self.challenge_failed = True
            self.violation_reason = (
                f"Max drawdown breached: {self.total_pnl/ib:.2%} "
                f"(limit {self.config.max_dd_hard_pct:.2%})"
            )
            raise FTMOViolationError(self.violation_reason)

        # Check profit target
        if self.total_pnl / ib >= self.config.profit_target_pct:
            if len(self.trade_days) >= self.config.min_trade_days:
                self.challenge_passed = True

    # ------------------------------------------------------------------
    # Pre-trade checks
    # ------------------------------------------------------------------

    def check_order(
        self,
        entry_price: float,
        stop_loss: float,
        take_profit: float,
        lot_size: float,
        direction: str,   # "buy" | "sell"
        trade_datetime: datetime,
        pip_value: float = 10.0,        # USD per pip per standard lot
        news_times: Optional[list] = None,
    ) -> dict:
        """
        Validate a proposed order against all FTMO rules.
        Returns {"approved": True/False, "reason": str, "recommended_lots": float}
        Raises FTMOViolationError if a hard rule is violated.
        """
        self.update_day(trade_datetime.date())

        result = {"approved": True, "reason": "OK", "recommended_lots": lot_size}

        if self.challenge_failed:
            raise FTMOViolationError("Challenge already failed — no more trading allowed.")

        # 1. Daily loss buffer check
        if self.daily_loss_remaining < 0:
            result.update({"approved": False, "reason": "Daily loss buffer exceeded — no new trades today."})
            return result

        # 2. Drawdown buffer check
        if self.drawdown_remaining < 0:
            result.update({"approved": False, "reason": "Drawdown buffer exceeded — no new trades."})
            return result

        # 3. Risk-reward ratio
        if direction == "buy":
            sl_pips = abs(entry_price - stop_loss)
            tp_pips = abs(take_profit - entry_price)
        else:
            sl_pips = abs(stop_loss - entry_price)
            tp_pips = abs(entry_price - take_profit)

        if sl_pips == 0:
            result.update({"approved": False, "reason": "Stop loss equals entry price."})
            return result

        rr = tp_pips / sl_pips
        if rr < self.config.min_rr_ratio:
            result.update({
                "approved": False,
                "reason": f"R:R {rr:.2f} below minimum {self.config.min_rr_ratio:.1f}:1"
            })
            return result

        # 4. Position sizing (max 1% risk of current equity)
        max_risk_amount = self.current_equity * self.config.max_risk_per_trade_pct
        risk_per_lot    = sl_pips * pip_value
        if risk_per_lot > 0:
            max_lots = max_risk_amount / risk_per_lot
        else:
            max_lots = lot_size

        if lot_size > max_lots:
            result["recommended_lots"] = round(max_lots, 2)
            result["reason"] = f"Lot size reduced from {lot_size} to {result['recommended_lots']} (1% risk rule)"

        # 5. News blackout
        if news_times:
            blackout = timedelta(minutes=self.config.news_blackout_minutes)
            for news_time in news_times:
                if isinstance(news_time, str):
                    news_time = datetime.fromisoformat(news_time)
                if abs((trade_datetime - news_time).total_seconds()) < blackout.total_seconds():
                    result.update({
                        "approved": False,
                        "reason": f"News blackout: {news_time.strftime('%H:%M')} ±{self.config.news_blackout_minutes}min"
                    })
                    return result

        return result

    # ------------------------------------------------------------------
    # Status report
    # ------------------------------------------------------------------

    def status(self) -> dict:
        ib = self.config.initial_balance
        return {
            "initial_balance":   ib,
            "current_equity":    round(self.current_equity, 2),
            "total_pnl":         round(self.total_pnl, 2),
            "total_pnl_pct":     f"{self.total_pnl/ib:.2%}",
            "daily_pnl":         round(self.daily_pnl, 2),
            "daily_pnl_pct":     f"{self.daily_pnl/ib:.2%}",
            "daily_loss_remaining": f"{self.daily_loss_remaining/ib:.2%}",
            "drawdown_remaining":   f"{self.drawdown_remaining/ib:.2%}",
            "profit_needed":     round(self.profit_needed, 2),
            "trade_days":        len(self.trade_days),
            "min_trade_days":    self.config.min_trade_days,
            "challenge_passed":  self.challenge_passed,
            "challenge_failed":  self.challenge_failed,
            "violation_reason":  self.violation_reason,
        }
