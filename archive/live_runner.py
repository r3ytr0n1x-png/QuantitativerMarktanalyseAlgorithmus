"""
Live Trading Runner
===================
The main loop that runs the bot live (or on paper/demo).

Architecture:
  ┌─────────────────────────────────────────────────┐
  │                  LiveRunner                      │
  │                                                  │
  │  MT5Connector  →  SMCEngine  →  FTMOGuard        │
  │       ↓               ↓            ↓             │
  │  AlmanacFilter    Signal OK?   Risk Check        │
  │       ↓               ↓            ↓             │
  │  OrderExecution  ←  Final Decision               │
  │       ↓                                          │
  │  TradeJournal  +  TelegramNotifier               │
  └─────────────────────────────────────────────────┘

Loop interval:  fires on each closed LTF bar (default: M15 = every 15 min)
Market hours:   configurable session filter (e.g. London + NY only)

Usage:
  # Demo mode (MockMT5, no real trades):
  python live_runner.py --mock

  # Live mode (real MT5, real trades on a demo account first!):
  python live_runner.py --symbol NAS100 --ltf M15

  # Multiple symbols:
  python live_runner.py --symbols NAS100,XAUUSD,EURUSD
"""

from __future__ import annotations

import os
import sys
import time
import logging
import argparse
import signal as os_signal
from datetime import datetime, date, timedelta
from typing import Optional
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).parent))

from live.mt5_connector   import create_mt5, MT5Base
from signals.smc_engine   import SMCSignalEngine, SMCSignal
from risk.ftmo_guard      import FTMOState, FTMOConfig, FTMOViolationError
from journal.trade_journal import TradeJournal, TradeRecord, EquitySnapshot
from notifications.telegram_notifier import TelegramNotifier
from strategies.almanac_signals import almanac_bias_score
from data.fetcher import add_basic_indicators

# Configure logging
logging.basicConfig(
    level    = logging.INFO,
    format   = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt  = "%Y-%m-%d %H:%M:%S",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("journal/bot.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("live_runner")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

class BotConfig:
    # Symbols to trade
    symbols:    list[str] = ["NAS100", "XAUUSD", "EURUSD"]

    # Timeframes
    htf: str = "H4"
    mtf: str = "H1"
    ltf: str = "M15"

    # Session filter (UTC hours) — only trade during active sessions
    session_start_utc: int = 7    # London open
    session_end_utc:   int = 20   # NY close

    # News blackout (minutes before/after high-impact event)
    news_blackout_min: int = 30

    # Loop interval in seconds (should match LTF bar close)
    loop_interval_sec: int = 60 * 15    # 15 minutes

    # FTMO challenge settings
    initial_balance:   float = 100_000.0

    # Almanac filter
    use_almanac: bool = True
    almanac_min_score: int = 0       # minimum almanac score to allow trading

    # Risk
    risk_per_trade_pct: float = 0.01  # 1% of equity
    magic_number:       int   = 20260101

    # Mock mode
    mock: bool = False


# ---------------------------------------------------------------------------
# Live Runner
# ---------------------------------------------------------------------------

class LiveRunner:
    def __init__(self, config: BotConfig):
        self.config  = config
        self._running = False

        # Components
        self.mt5      = create_mt5(mock=config.mock, initial_balance=config.initial_balance)
        self.journal  = TradeJournal(initial_balance=config.initial_balance)
        self.notifier = TelegramNotifier()
        self.ftmo     = self._init_ftmo_state()

        # Per-symbol signal engines
        self.engines: dict[str, SMCSignalEngine] = {
            sym: SMCSignalEngine(
                mt5=self.mt5, symbol=sym,
                htf=config.htf, mtf=config.mtf, ltf=config.ltf,
            )
            for sym in config.symbols
        }

        # Auto-connect on construction (needed for journal restore etc.)
        self.mt5.connect()

        # Track open positions per symbol (ticket → symbol mapping)
        self._open_tickets: dict[int, str] = {}

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    def _init_ftmo_state(self) -> FTMOState:
        """Restore FTMO state from journal (surviving restarts)."""
        ftmo_cfg = FTMOConfig(initial_balance=self.config.initial_balance)
        state    = FTMOState(config=ftmo_cfg)

        # Restore from journal
        total_pnl  = self.journal.get_total_pnl()
        daily_pnl  = self.journal.get_daily_pnl()
        trade_days = self.journal.get_open_trade_days()

        state.total_pnl     = total_pnl
        state.daily_pnl     = daily_pnl
        state.current_equity = self.config.initial_balance + total_pnl
        state.trade_days    = set(range(trade_days))  # approximate for count
        state.current_day   = date.today()

        if total_pnl != 0:
            log.info(
                f"FTMO state restored | "
                f"Total PnL: {total_pnl:+.2f} | "
                f"Daily PnL: {daily_pnl:+.2f} | "
                f"Trade days: {trade_days}"
            )

        return state

    def start(self) -> None:
        """Connect and enter the main loop."""
        log.info("=" * 60)
        log.info("FTMO Algo Bot starting...")
        log.info(f"  Mode:    {'MOCK (simulation)' if self.config.mock else 'LIVE'}")
        log.info(f"  Symbols: {', '.join(self.config.symbols)}")
        log.info(f"  TF:      {self.config.htf} / {self.config.mtf} / {self.config.ltf}")
        log.info("=" * 60)

        if not self.mt5.connect():
            log.error("Failed to connect to MT5. Exiting.")
            return

        acct = self.mt5.account_info()
        log.info(
            f"Account: {acct.login} | {acct.server} | "
            f"Balance: {acct.balance:,.2f} {acct.currency} | "
            f"Leverage: 1:{acct.leverage}"
        )

        self.notifier.send_text(
            f"🤖 *FTMO Bot started*\n"
            f"Mode: `{'MOCK' if self.config.mock else 'LIVE'}`\n"
            f"Symbols: `{', '.join(self.config.symbols)}`\n"
            f"Account: `{acct.login}` @ `{acct.server}`"
        )

        self._running = True
        self._main_loop()

    def stop(self) -> None:
        log.info("Shutdown requested — closing positions and disconnecting...")
        self._running = False
        self.mt5.close_all_positions()
        self.mt5.disconnect()
        self._send_daily_summary()
        log.info("Bot stopped.")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _main_loop(self) -> None:
        """Run until stopped or FTMO challenge ends."""
        last_summary_date = None

        while self._running:
            try:
                now = datetime.utcnow()

                # Daily summary at session close
                if now.hour == 21 and last_summary_date != date.today():
                    self._send_daily_summary()
                    last_summary_date = date.today()

                # Session filter — only trade during active hours
                if not self._in_session(now):
                    log.debug(f"Outside session ({now.hour}:00 UTC), sleeping...")
                    time.sleep(60)
                    continue

                # FTMO guard — don't trade if limits hit
                if self.ftmo.challenge_failed:
                    log.warning("FTMO challenge FAILED — bot stopped.")
                    self.notifier.send_ftmo_warning(
                        "max_dd", self.ftmo.total_pnl / self.config.initial_balance,
                        -0.10, 0.0
                    )
                    break

                if self.ftmo.challenge_passed:
                    log.info("🎉 FTMO challenge PASSED! Well done!")
                    self.notifier.send_text(
                        "🎉 *FTMO CHALLENGE PASSED!*\n"
                        f"Total PnL: `{self.ftmo.total_pnl:+.2f} USD`\n"
                        f"Trade days: `{len(self.ftmo.trade_days)}`"
                    )
                    break

                # Update FTMO daily state
                self.ftmo.update_day(date.today())

                # Check FTMO daily limit approaching (warn at 75% of buffer)
                daily_pct = self.ftmo.daily_pnl / self.config.initial_balance
                if daily_pct < -0.03 and not getattr(self, "_daily_warned", False):
                    self._daily_warned = True
                    self.notifier.send_ftmo_warning(
                        "approaching_daily", daily_pct, -0.05,
                        self.ftmo.daily_loss_remaining / self.config.initial_balance
                    )

                # ── Manage existing positions ──
                self._manage_open_positions()

                # ── Scan for new signals ──
                if self.ftmo.daily_loss_remaining > 0 and self.ftmo.drawdown_remaining > 0:
                    self._scan_for_signals(now)

                # ── Log equity snapshot ──
                self._log_equity_snapshot()

                # Sleep until next bar
                time.sleep(self.config.loop_interval_sec)

            except KeyboardInterrupt:
                log.info("Keyboard interrupt received.")
                break
            except Exception as e:
                log.exception(f"Unhandled error in main loop: {e}")
                self.notifier.send_error("main_loop", str(e))
                time.sleep(30)  # brief pause before retry

        self.stop()

    # ------------------------------------------------------------------
    # Signal scanning
    # ------------------------------------------------------------------

    def _scan_for_signals(self, now: datetime) -> None:
        for symbol in self.config.symbols:
            # Skip if already in a position on this symbol
            existing = self.mt5.get_open_positions(symbol)
            if existing:
                continue

            try:
                engine = self.engines[symbol]
                signal = engine.scan()
            except Exception as e:
                log.error(f"Signal scan error for {symbol}: {e}")
                self.notifier.send_error(f"scan_{symbol}", str(e))
                continue

            if signal is None:
                log.debug(f"{symbol}: no signal")
                continue

            log.info(
                f"Signal: {symbol} {signal.direction.upper()} | "
                f"Score: {signal.score} | RR: {signal.risk_reward:.1f} | "
                f"Confluence: {signal.confluence}"
            )

            # Almanac filter
            if self.config.use_almanac:
                try:
                    df_proxy = self.mt5.get_ohlcv(symbol, self.config.htf, 500)
                    df_proxy = add_basic_indicators(df_proxy)
                    bias     = almanac_bias_score(df_proxy, date.today())
                    a_score  = bias["total_score"]
                except Exception:
                    a_score  = 0

                if a_score < self.config.almanac_min_score:
                    log.info(f"{symbol}: almanac score {a_score} < threshold, skipping")
                    self.journal.log_signal(signal, executed=False,
                                            skip_reason=f"almanac_score_{a_score}")
                    continue
            else:
                a_score = 0

            # FTMO pre-trade check
            sym_info = self.mt5.symbol_info(symbol)
            sl_distance = abs(signal.entry_price - signal.stop_loss)
            lots = self._calculate_lots(sl_distance, sym_info)

            try:
                check = self.ftmo.check_order(
                    entry_price=signal.entry_price,
                    stop_loss=signal.stop_loss,
                    take_profit=signal.take_profit,
                    lot_size=lots,
                    direction=signal.direction,
                    trade_datetime=now,
                )
            except FTMOViolationError as e:
                log.warning(f"FTMO block: {e}")
                continue

            if not check["approved"]:
                log.info(f"Trade rejected: {check['reason']}")
                self.journal.log_signal(signal, executed=False, skip_reason=check["reason"])
                continue

            lots = check["recommended_lots"]

            # Execute
            self._execute_signal(signal, lots, a_score)

    # ------------------------------------------------------------------
    # Order execution
    # ------------------------------------------------------------------

    def _execute_signal(self, signal: SMCSignal, lots: float, almanac_score: int) -> None:
        log.info(
            f"Executing: {signal.direction.upper()} {lots} {signal.symbol} "
            f"| SL:{signal.stop_loss:.5f} TP:{signal.take_profit:.5f}"
        )

        result = self.mt5.place_market_order(
            symbol    = signal.symbol,
            direction = signal.direction,
            lots      = lots,
            sl_price  = signal.stop_loss,
            tp_price  = signal.take_profit,
            comment   = f"ftmo_bot_{signal.score}c",
            magic     = self.config.magic_number,
        )

        if not result.get("success"):
            log.error(f"Order failed: {result}")
            self.notifier.send_error("order_execution", str(result))
            return

        ticket = result["ticket"]
        self._open_tickets[ticket] = signal.symbol

        self.notifier.send_order_placed(
            symbol=signal.symbol, direction=signal.direction,
            lots=lots, entry_price=result["price"],
            sl=signal.stop_loss, tp=signal.take_profit, ticket=ticket,
        )

        self.journal.log_signal(signal, executed=True)
        log.info(f"Order placed successfully | ticket #{ticket}")

    # ------------------------------------------------------------------
    # Position management
    # ------------------------------------------------------------------

    def _manage_open_positions(self) -> None:
        """Check for closed positions (SL/TP hit by broker) and record them."""
        known_tickets = set(self._open_tickets.keys())
        for ticket in list(known_tickets):
            positions = self.mt5.get_open_positions()
            open_tickets = {p.ticket for p in positions}

            if ticket not in open_tickets:
                # Position was closed by the broker (SL or TP)
                symbol = self._open_tickets.pop(ticket, "UNKNOWN")
                log.info(f"Position #{ticket} ({symbol}) closed by broker (SL/TP)")
                self._record_closed_trade(ticket, symbol, "tp_or_sl")

    def _record_closed_trade(
        self,
        ticket:      int,
        symbol:      str,
        exit_reason: str,
    ) -> None:
        """
        Fetch trade history from MT5 and record to journal.
        On MockMT5 this creates a synthetic record.
        """
        try:
            # On real MT5: use history_deals_get(position=ticket)
            # For now, create a synthetic record for mock mode
            acct      = self.mt5.account_info()
            pnl       = getattr(acct, "profit", 0.0)  # rough proxy for mock
            pnl_pct   = pnl / self.config.initial_balance

            record = TradeRecord(
                ticket=ticket, symbol=symbol, direction="unknown",
                entry_price=0.0, exit_price=0.0,
                stop_loss=0.0, take_profit=0.0, lot_size=0.0,
                entry_time=datetime.now().isoformat(),
                exit_time=datetime.now().isoformat(),
                pnl_usd=pnl, pnl_pct=pnl_pct,
                exit_reason=exit_reason,
            )
            self.journal.log_trade(record)
            self.ftmo.record_trade(pnl, date.today())

            self.notifier.send_trade_closed(
                symbol=symbol, direction="closed", lots=0,
                entry=0, exit_price=0, pnl_usd=pnl, pnl_pct=pnl_pct,
                exit_reason=exit_reason, ticket=ticket,
            )

        except Exception as e:
            log.error(f"Error recording closed trade #{ticket}: {e}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _in_session(self, now: datetime) -> bool:
        """True if current UTC hour is within the trading session."""
        return self.config.session_start_utc <= now.hour < self.config.session_end_utc

    def _calculate_lots(self, sl_distance: float, sym_info) -> float:
        """Calculate lot size for 1% risk of current equity."""
        equity     = self.ftmo.current_equity
        risk_amt   = equity * self.config.risk_per_trade_pct
        pip_value  = 10.0   # USD per pip per standard lot (approximate)
        sl_pips    = sl_distance / sym_info.point / 10 if sym_info.point > 0 else 1
        lots       = risk_amt / (sl_pips * pip_value)
        lots       = max(sym_info.volume_min, min(lots, sym_info.volume_max))
        lots       = round(round(lots / sym_info.volume_step) * sym_info.volume_step, 2)
        return lots

    def _log_equity_snapshot(self) -> None:
        acct = self.mt5.account_info()
        self.journal.log_equity(EquitySnapshot(
            snapshot_date     = datetime.now().isoformat(),
            equity            = acct.equity,
            balance           = acct.balance,
            daily_pnl         = self.ftmo.daily_pnl,
            total_pnl         = self.ftmo.total_pnl,
            open_positions    = len(self.mt5.get_open_positions()),
            trade_days_so_far = len(self.ftmo.trade_days),
        ))

    def _send_daily_summary(self) -> None:
        acct = self.mt5.account_info()
        status = self.journal.ftmo_status()
        self.notifier.send_daily_summary(
            trades_today  = len(self.journal.get_trades_today()),
            pnl_today_usd = self.ftmo.daily_pnl,
            pnl_today_pct = self.ftmo.daily_pnl / self.config.initial_balance,
            total_pnl_pct = self.ftmo.total_pnl / self.config.initial_balance,
            equity        = acct.equity,
            trade_days    = len(self.ftmo.trade_days),
        )


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="FTMO Algo Bot — Live Runner")
    parser.add_argument("--mock",    action="store_true",  help="Run in simulation mode (no real trades)")
    parser.add_argument("--symbols", default="NAS100,XAUUSD,EURUSD", help="Comma-separated symbols")
    parser.add_argument("--htf",     default="H4",         help="Higher timeframe (default: H4)")
    parser.add_argument("--mtf",     default="H1",         help="Middle timeframe (default: H1)")
    parser.add_argument("--ltf",     default="M15",        help="Lower timeframe (default: M15)")
    parser.add_argument("--balance", default=100_000.0, type=float, help="Initial account balance")
    parser.add_argument("--risk",    default=0.01, type=float, help="Risk per trade (default: 0.01 = 1%)")
    args = parser.parse_args()

    cfg = BotConfig()
    cfg.symbols          = [s.strip() for s in args.symbols.split(",")]
    cfg.htf              = args.htf
    cfg.mtf              = args.mtf
    cfg.ltf              = args.ltf
    cfg.initial_balance  = args.balance
    cfg.risk_per_trade_pct = args.risk
    cfg.mock             = args.mock

    runner = LiveRunner(cfg)

    # Graceful shutdown on Ctrl+C or SIGTERM
    def _shutdown(sig, frame):
        log.info(f"Signal {sig} received, shutting down...")
        runner.stop()
        sys.exit(0)

    os_signal.signal(os_signal.SIGINT,  _shutdown)
    os_signal.signal(os_signal.SIGTERM, _shutdown)

    runner.start()


if __name__ == "__main__":
    main()
