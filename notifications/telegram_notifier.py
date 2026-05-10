"""
Telegram Notifier
=================
Sends real-time alerts to your Telegram bot for:
  - New signal detected (with full confluence details)
  - Order placed / filled
  - SL or TP hit (with PnL)
  - FTMO daily/total limit warning
  - Daily summary report
  - Error alerts

Setup (one-time):
  1. Create a bot via @BotFather → get BOT_TOKEN
  2. Send any message to your bot, then visit:
     https://api.telegram.org/bot<TOKEN>/getUpdates
     → copy your chat_id
  3. Add to .env:
     TELEGRAM_BOT_TOKEN=123456789:ABC...xyz
     TELEGRAM_CHAT_ID=987654321

Then:
  notifier = TelegramNotifier()
  notifier.send_signal(signal)
"""

from __future__ import annotations

import os
import logging
import requests
from datetime import datetime, date
from typing import Optional

log = logging.getLogger(__name__)

# Telegram message length limit
MAX_MESSAGE_LEN = 4096


class TelegramNotifier:
    """
    Sends formatted Markdown messages to a Telegram chat.
    All methods are safe to call even if Telegram is not configured —
    they degrade gracefully to a log warning.
    """

    def __init__(
        self,
        bot_token: Optional[str] = None,
        chat_id:   Optional[str] = None,
        enabled:   bool = True,
    ):
        self.token   = bot_token or os.getenv("TELEGRAM_BOT_TOKEN", "")
        self.chat_id = chat_id   or os.getenv("TELEGRAM_CHAT_ID", "")
        self.enabled = enabled and bool(self.token) and bool(self.chat_id)

        if enabled and not self.enabled:
            log.warning(
                "Telegram not configured. Set TELEGRAM_BOT_TOKEN and "
                "TELEGRAM_CHAT_ID in .env to enable notifications."
            )

    # ------------------------------------------------------------------
    # High-level alert methods
    # ------------------------------------------------------------------

    def send_signal(self, signal) -> None:
        """Alert: new SMC signal detected."""
        direction_emoji = "📈" if signal.direction == "buy" else "📉"
        rr = signal.risk_reward

        lines = [
            f"{direction_emoji} *NEW SIGNAL — {signal.symbol}*",
            f"",
            f"Direction:  `{signal.direction.upper()}`",
            f"Entry:      `{signal.entry_price:.5f}`",
            f"Stop Loss:  `{signal.stop_loss:.5f}`",
            f"Take Profit:`{signal.take_profit:.5f}`",
            f"R:R Ratio:  `1:{rr:.1f}`",
            f"",
            f"*Confluence ({signal.score}/5):*",
        ]
        for c in signal.confluence:
            lines.append(f"  ✅ `{c}`")

        lines += [
            f"",
            f"HTF Bias: `{signal.htf_bias.upper()}`",
            f"Time: `{signal.signal_time.strftime('%Y-%m-%d %H:%M')}`",
        ]

        self._send("\n".join(lines))

    def send_order_placed(
        self,
        symbol: str,
        direction: str,
        lots: float,
        entry_price: float,
        sl: float,
        tp: float,
        ticket: int,
    ) -> None:
        emoji = "🟢" if direction == "buy" else "🔴"
        msg = (
            f"{emoji} *ORDER PLACED — {symbol}*\n\n"
            f"Ticket:  `#{ticket}`\n"
            f"Type:    `{direction.upper()} {lots} lots`\n"
            f"Entry:   `{entry_price:.5f}`\n"
            f"SL:      `{sl:.5f}`\n"
            f"TP:      `{tp:.5f}`\n"
            f"Time:    `{datetime.now().strftime('%H:%M:%S')}`"
        )
        self._send(msg)

    def send_trade_closed(
        self,
        symbol:     str,
        direction:  str,
        lots:       float,
        entry:      float,
        exit_price: float,
        pnl_usd:    float,
        pnl_pct:    float,
        exit_reason: str,
        ticket:     int,
    ) -> None:
        if pnl_usd >= 0:
            emoji = "✅"
            result = "WIN"
        else:
            emoji = "❌"
            result = "LOSS"

        pnl_sign = "+" if pnl_usd >= 0 else ""

        msg = (
            f"{emoji} *TRADE CLOSED — {result}*\n\n"
            f"Symbol:  `{symbol}`\n"
            f"Ticket:  `#{ticket}`\n"
            f"Type:    `{direction.upper()} {lots} lots`\n"
            f"Entry:   `{entry:.5f}`\n"
            f"Exit:    `{exit_price:.5f}`\n"
            f"Reason:  `{exit_reason}`\n"
            f"PnL:     `{pnl_sign}{pnl_usd:.2f} USD ({pnl_sign}{pnl_pct:.2%})`\n"
            f"Time:    `{datetime.now().strftime('%H:%M:%S')}`"
        )
        self._send(msg)

    def send_ftmo_warning(
        self,
        warning_type: str,   # "daily_limit" | "max_dd" | "approaching_limit"
        current_pct:  float,
        limit_pct:    float,
        remaining:    float,
    ) -> None:
        emoji = "🚨" if warning_type in ("daily_limit", "max_dd") else "⚠️"
        labels = {
            "daily_limit":      "DAILY LOSS LIMIT HIT",
            "max_dd":           "MAX DRAWDOWN HIT",
            "approaching_daily": "Approaching daily limit",
            "approaching_dd":   "Approaching max drawdown",
        }
        label = labels.get(warning_type, warning_type.upper())

        msg = (
            f"{emoji} *FTMO ALERT — {label}*\n\n"
            f"Current:   `{current_pct:.2%}`\n"
            f"Limit:     `{limit_pct:.2%}`\n"
            f"Remaining: `{remaining:.2%}`\n"
            f"Time:      `{datetime.now().strftime('%H:%M:%S')}`\n\n"
        )
        if warning_type in ("daily_limit", "max_dd"):
            msg += "🛑 *Trading halted for today.*"

        self._send(msg)

    def send_daily_summary(
        self,
        trades_today:  int,
        pnl_today_usd: float,
        pnl_today_pct: float,
        total_pnl_pct: float,
        equity:        float,
        trade_days:    int,
        profit_target_pct: float = 0.10,
    ) -> None:
        direction = "📈" if pnl_today_usd >= 0 else "📉"
        sign      = "+" if pnl_today_usd >= 0 else ""
        progress  = min(total_pnl_pct / profit_target_pct * 100, 100)
        bar_filled = int(progress / 10)
        progress_bar = "█" * bar_filled + "░" * (10 - bar_filled)

        msg = (
            f"📊 *DAILY SUMMARY — {date.today().strftime('%d %b %Y')}*\n\n"
            f"{direction} Daily PnL: `{sign}{pnl_today_usd:.2f} USD ({sign}{pnl_today_pct:.2%})`\n"
            f"Trades today: `{trades_today}`\n"
            f"Equity: `${equity:,.2f}`\n\n"
            f"*FTMO Progress:*\n"
            f"`{progress_bar}` {total_pnl_pct:.2%} / {profit_target_pct:.0%}\n"
            f"Trade days: `{trade_days}/4 min`"
        )
        self._send(msg)

    def send_error(self, context: str, error: str) -> None:
        msg = (
            f"🔧 *BOT ERROR*\n\n"
            f"Context: `{context}`\n"
            f"Error: `{error[:200]}`\n"
            f"Time: `{datetime.now().strftime('%H:%M:%S')}`"
        )
        self._send(msg)

    def send_text(self, text: str) -> None:
        """Send arbitrary text message."""
        self._send(text)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _send(self, text: str) -> bool:
        if not self.enabled:
            log.info(f"[Telegram disabled] {text[:80]}...")
            return False

        # Truncate to Telegram limit
        if len(text) > MAX_MESSAGE_LEN:
            text = text[:MAX_MESSAGE_LEN - 20] + "\n...(truncated)"

        url     = f"https://api.telegram.org/bot{self.token}/sendMessage"
        payload = {
            "chat_id":    self.chat_id,
            "text":       text,
            "parse_mode": "Markdown",
        }

        try:
            resp = requests.post(url, json=payload, timeout=10)
            if not resp.ok:
                log.error(f"Telegram send failed: {resp.status_code} {resp.text[:100]}")
                return False
            return True
        except requests.RequestException as e:
            log.error(f"Telegram request error: {e}")
            return False
