"""
Trade Journal
=============
Persists every trade to a local SQLite database and CSV export.
Provides statistics, FTMO progress tracking, and equity curve data.

Tables:
  trades      — one row per closed trade
  equity_log  — daily equity snapshots
  signals     — all signals (even non-executed ones, for analysis)

The journal is the single source of truth for the live bot's P&L.
The FTMO Guard reads from the journal on startup to restore state.
"""

from __future__ import annotations

import sqlite3
import csv
import os
import json
import logging
from datetime import datetime, date
from dataclasses import dataclass, asdict, field
from typing import Optional
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

DB_PATH  = Path(os.getenv("JOURNAL_DB",  "journal/ftmo_journal.db"))
CSV_PATH = Path(os.getenv("JOURNAL_CSV", "journal/trades.csv"))


# ---------------------------------------------------------------------------
# Data class
# ---------------------------------------------------------------------------

@dataclass
class TradeRecord:
    # Identity
    ticket:         int
    symbol:         str
    direction:      str         # "buy" | "sell"

    # Prices
    entry_price:    float
    exit_price:     float
    stop_loss:      float
    take_profit:    float
    lot_size:       float

    # Timing
    entry_time:     str         # ISO datetime string
    exit_time:      str

    # PnL
    pnl_usd:        float
    pnl_pct:        float       # relative to initial account balance
    commission_usd: float = 0.0
    swap_usd:       float = 0.0

    # Outcome
    exit_reason:    str = ""    # "tp" | "sl" | "manual" | "ftmo_guard"

    # Context
    htf_bias:       str = ""
    confluence:     str = ""    # JSON list
    almanac_score:  int = 0
    notes:          str = ""

    @property
    def net_pnl(self) -> float:
        return self.pnl_usd - self.commission_usd - self.swap_usd

    @property
    def is_winner(self) -> bool:
        return self.pnl_usd > 0


@dataclass
class EquitySnapshot:
    snapshot_date: str          # ISO date
    equity:        float
    balance:       float
    daily_pnl:     float
    total_pnl:     float
    open_positions: int
    trade_days_so_far: int


# ---------------------------------------------------------------------------
# Journal class
# ---------------------------------------------------------------------------

class TradeJournal:
    """
    SQLite-backed trade journal.
    Thread-safe for single-process use (no concurrent writers).
    """

    def __init__(
        self,
        db_path:  Path = DB_PATH,
        csv_path: Path = CSV_PATH,
        initial_balance: float = 100_000.0,
    ):
        self.db_path         = Path(db_path)
        self.csv_path        = Path(csv_path)
        self.initial_balance = initial_balance

        # Ensure directories exist
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)

        self._init_db()

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS trades (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    ticket          INTEGER UNIQUE,
                    symbol          TEXT,
                    direction       TEXT,
                    entry_price     REAL,
                    exit_price      REAL,
                    stop_loss       REAL,
                    take_profit     REAL,
                    lot_size        REAL,
                    entry_time      TEXT,
                    exit_time       TEXT,
                    pnl_usd         REAL,
                    pnl_pct         REAL,
                    commission_usd  REAL DEFAULT 0,
                    swap_usd        REAL DEFAULT 0,
                    exit_reason     TEXT,
                    htf_bias        TEXT,
                    confluence      TEXT,
                    almanac_score   INTEGER DEFAULT 0,
                    notes           TEXT
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS equity_log (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    snapshot_date   TEXT UNIQUE,
                    equity          REAL,
                    balance         REAL,
                    daily_pnl       REAL,
                    total_pnl       REAL,
                    open_positions  INTEGER,
                    trade_days_so_far INTEGER
                )
            """)
            conn.execute("""
                CREATE TABLE IF NOT EXISTS signals (
                    id              INTEGER PRIMARY KEY AUTOINCREMENT,
                    signal_time     TEXT,
                    symbol          TEXT,
                    direction       TEXT,
                    entry_price     REAL,
                    stop_loss       REAL,
                    take_profit     REAL,
                    rr_ratio        REAL,
                    score           INTEGER,
                    confluence      TEXT,
                    executed        INTEGER DEFAULT 0,
                    skip_reason     TEXT
                )
            """)
            conn.commit()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    # ------------------------------------------------------------------
    # Write methods
    # ------------------------------------------------------------------

    def log_trade(self, trade: TradeRecord) -> None:
        """Persist a closed trade."""
        row = asdict(trade)
        if isinstance(row.get("confluence"), list):
            row["confluence"] = json.dumps(row["confluence"])

        with self._conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO trades
                (ticket, symbol, direction, entry_price, exit_price,
                 stop_loss, take_profit, lot_size, entry_time, exit_time,
                 pnl_usd, pnl_pct, commission_usd, swap_usd,
                 exit_reason, htf_bias, confluence, almanac_score, notes)
                VALUES
                (:ticket, :symbol, :direction, :entry_price, :exit_price,
                 :stop_loss, :take_profit, :lot_size, :entry_time, :exit_time,
                 :pnl_usd, :pnl_pct, :commission_usd, :swap_usd,
                 :exit_reason, :htf_bias, :confluence, :almanac_score, :notes)
            """, row)
            conn.commit()

        self._append_csv(trade)
        log.info(
            f"Trade logged | {trade.symbol} {trade.direction.upper()} "
            f"PnL: {trade.pnl_usd:+.2f} USD | Ticket #{trade.ticket}"
        )

    def log_equity(self, snapshot: EquitySnapshot) -> None:
        """Snapshot today's equity state."""
        with self._conn() as conn:
            conn.execute("""
                INSERT OR REPLACE INTO equity_log
                (snapshot_date, equity, balance, daily_pnl, total_pnl,
                 open_positions, trade_days_so_far)
                VALUES
                (:snapshot_date, :equity, :balance, :daily_pnl, :total_pnl,
                 :open_positions, :trade_days_so_far)
            """, asdict(snapshot))
            conn.commit()

    def log_signal(
        self,
        signal,
        executed:    bool = False,
        skip_reason: str  = "",
    ) -> None:
        """Log every signal (executed or not) for analysis."""
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO signals
                (signal_time, symbol, direction, entry_price, stop_loss,
                 take_profit, rr_ratio, score, confluence, executed, skip_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                str(signal.signal_time), signal.symbol, signal.direction,
                signal.entry_price, signal.stop_loss, signal.take_profit,
                round(signal.risk_reward, 2), signal.score,
                json.dumps(signal.confluence), int(executed), skip_reason,
            ))
            conn.commit()

    # ------------------------------------------------------------------
    # Read methods
    # ------------------------------------------------------------------

    def get_all_trades(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query("SELECT * FROM trades ORDER BY entry_time", conn)

    def get_trades_today(self) -> pd.DataFrame:
        today = date.today().isoformat()
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM trades WHERE DATE(entry_time) = ?",
                conn, params=(today,)
            )

    def get_equity_curve(self) -> pd.DataFrame:
        with self._conn() as conn:
            return pd.read_sql_query(
                "SELECT * FROM equity_log ORDER BY snapshot_date", conn
            )

    def get_open_trade_days(self) -> int:
        """Count distinct trade days (for FTMO min. 4 days requirement)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT COUNT(DISTINCT DATE(entry_time)) as n FROM trades"
            ).fetchone()
            return row["n"] if row else 0

    def get_total_pnl(self) -> float:
        with self._conn() as conn:
            row = conn.execute("SELECT SUM(pnl_usd) as total FROM trades").fetchone()
            return float(row["total"] or 0)

    def get_daily_pnl(self, for_date: Optional[date] = None) -> float:
        day = (for_date or date.today()).isoformat()
        with self._conn() as conn:
            row = conn.execute(
                "SELECT SUM(pnl_usd) as total FROM trades WHERE DATE(exit_time) = ?",
                (day,)
            ).fetchone()
            return float(row["total"] or 0)

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def statistics(self) -> dict:
        """Full performance summary suitable for terminal display."""
        df = self.get_all_trades()
        if df.empty:
            return {"error": "No trades recorded yet."}

        wins   = df[df["pnl_usd"] > 0]
        losses = df[df["pnl_usd"] <= 0]

        total_pnl    = df["pnl_usd"].sum()
        win_rate     = len(wins) / len(df)
        avg_win      = wins["pnl_usd"].mean() if len(wins) else 0
        avg_loss     = losses["pnl_usd"].mean() if len(losses) else 0
        profit_factor = (
            abs(wins["pnl_usd"].sum() / losses["pnl_usd"].sum())
            if len(losses) > 0 and losses["pnl_usd"].sum() != 0
            else float("inf")
        )
        expectancy = (win_rate * avg_win) + ((1 - win_rate) * avg_loss)

        # By exit reason
        by_reason = df.groupby("exit_reason")["pnl_usd"].agg(["count", "sum", "mean"])

        # By symbol
        by_symbol = df.groupby("symbol")["pnl_usd"].agg(["count", "sum", "mean"])

        return {
            "total_trades":      len(df),
            "winning_trades":    len(wins),
            "losing_trades":     len(losses),
            "win_rate":          f"{win_rate:.1%}",
            "total_pnl_usd":     round(total_pnl, 2),
            "total_pnl_pct":     f"{total_pnl / self.initial_balance:.2%}",
            "avg_win_usd":       round(avg_win, 2),
            "avg_loss_usd":      round(avg_loss, 2),
            "profit_factor":     round(profit_factor, 2),
            "expectancy_usd":    round(expectancy, 2),
            "trade_days":        self.get_open_trade_days(),
            "by_exit_reason":    by_reason.to_dict(),
            "by_symbol":         by_symbol.to_dict(),
        }

    def ftmo_status(self) -> dict:
        """Quick FTMO challenge progress check."""
        total_pnl  = self.get_total_pnl()
        daily_pnl  = self.get_daily_pnl()
        trade_days = self.get_open_trade_days()
        equity     = self.initial_balance + total_pnl

        return {
            "initial_balance":  self.initial_balance,
            "current_equity":   round(equity, 2),
            "total_pnl_usd":    round(total_pnl, 2),
            "total_pnl_pct":    f"{total_pnl / self.initial_balance:.2%}",
            "daily_pnl_usd":    round(daily_pnl, 2),
            "daily_pnl_pct":    f"{daily_pnl / self.initial_balance:.2%}",
            "profit_target":    f"{self.initial_balance * 0.10:,.2f} USD (+10%)",
            "profit_remaining": round(max(0, self.initial_balance * 0.10 - total_pnl), 2),
            "daily_limit_used": f"{abs(min(0, daily_pnl)) / self.initial_balance:.2%} / 5%",
            "total_dd_used":    f"{abs(min(0, total_pnl)) / self.initial_balance:.2%} / 10%",
            "trade_days":       f"{trade_days} / 4 minimum",
            "challenge_progress": f"{min(100, total_pnl / (self.initial_balance * 0.10) * 100):.1f}%",
        }

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def _append_csv(self, trade: TradeRecord) -> None:
        """Append one row to the CSV export."""
        file_exists = self.csv_path.exists()
        with open(self.csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=asdict(trade).keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(asdict(trade))

    def export_csv(self) -> Path:
        """Export all trades to CSV. Returns path."""
        df = self.get_all_trades()
        df.to_csv(self.csv_path, index=False)
        log.info(f"Exported {len(df)} trades to {self.csv_path}")
        return self.csv_path
