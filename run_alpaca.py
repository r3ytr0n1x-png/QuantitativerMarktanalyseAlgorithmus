import sys
import time
import logging
from datetime import datetime, date
sys.path.insert(0, '.')

API_KEY    = "PKHEK5D2473RJOIDP2IY4LJTLQ"
API_SECRET = "54JNRnw3kw2k8p1K7qMBjzxajoN72ZBGVWVGBgtX9jbo"

from live.alpaca_connector import create_alpaca
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from risk.ftmo_guard import FTMOState, FTMOConfig, FTMOViolationError
from journal.trade_journal import TradeJournal, TradeRecord, EquitySnapshot
from notifications.telegram_notifier import TelegramNotifier
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("alpaca_bot")


class MurphyTrendStrategy(BaseStrategy):
    def __init__(self, rsi_entry_cross=50.0, stoch_max_entry=60.0,
                 require_momentum=False, cooldown=5):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.require_momentum = require_momentum
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        rsi_p = float(prev["rsi14"])
        stk   = float(row["stoch_k"])
        std_  = float(row["stoch_d"])
        stk_p = float(prev["stoch_k"])
        std_p = float(prev["stoch_d"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])
        mom    = float(row["momentum10"])
        mom_p  = float(prev["momentum10"])

        trend_up      = close > sma50 > sma200
        trend_down    = close < sma50 < sma200
        rsi_recovery  = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rejection = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull    = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear    = (stk < std_) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_bull      = (mom > 0 and mom > mom_p) if self.require_momentum else True
        mom_bear      = (mom < 0 and mom < mom_p) if self.require_momentum else True

        if trend_up and (rsi_recovery or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rejection or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


def run():
    print("=" * 55)
    print("FTMO Algo Bot -- Alpaca Paper Trading")
    print("Symbol: QQQ (NAS100 Proxy)")
    print("Strategie: Murphy Trend + RSI/Stochastic")
    print("=" * 55)

    alpaca   = create_alpaca(API_KEY, API_SECRET, paper=True)
    strategy = MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60,
                                    require_momentum=False, cooldown=5)
    ftmo     = FTMOState(config=FTMOConfig(initial_balance=100_000))
    notifier = TelegramNotifier()

    if not alpaca.connect():
        print("Verbindung fehlgeschlagen!")
        return

    acct = alpaca.account_info()
    print(f"Account: {acct.login}")
    print(f"Portfolio: ${acct.equity:,.2f}")
    print()

    scan_interval = 60 * 15  # 15 Minuten (15-Minuten-Strategie)
    loop = 0

    while True:
        loop += 1
        now = datetime.now()
        print(f"\n[{now.strftime('%H:%M:%S')}] Scan #{loop}")

        try:
            # Daten laden
            df = alpaca.get_ohlcv("NAS100", "M15", bars=500)
            df = add_basic_indicators(df)
            df = add_murphy_indicators(df)

            last = df.iloc[-1]
            close = float(last["Close"])
            rsi   = float(last["rsi14"])
            sma200 = float(last["sma200"])

            print(f"  QQQ:  ${close:.2f}  RSI: {rsi:.1f}  "
                  f"SMA200: ${sma200:.2f}  "
                  f"Trend: {'UP' if close > sma200 else 'DOWN'}")

            # Signal prüfen
            signal = strategy.generate_signal(df, len(df) - 1)
            print(f"  Signal: {signal.upper()}")

            # Offene Positionen
            positions = alpaca.get_open_positions("NAS100")
            print(f"  Positionen: {len(positions)}")
            for p in positions:
                print(f"    {p.type.upper()} {p.volume} Aktien @ "
                      f"${p.open_price:.2f}  PnL: ${p.profit:+.2f}")

            # FTMO Check
            ftmo.update_day(date.today())
            if ftmo.daily_loss_remaining <= 0:
                print("  FTMO: Tageslimit erreicht -- kein Trading heute")
                time.sleep(scan_interval)
                continue

            # Order ausführen
            if signal == "buy" and len(positions) == 0:
                acct  = alpaca.account_info()
                risk  = acct.equity * 0.005       # 0.5% Risiko
                atr   = float(last.get("ATR14", close * 0.01))
                sl    = close - atr * 1.5
                tp    = close + atr * 4.5         # 1:3 RR
                qty   = max(1, int(risk / (atr * 1.5)))

                print(f"\n  *** BUY SIGNAL ***")
                print(f"  Entry: ${close:.2f}  SL: ${sl:.2f}  "
                      f"TP: ${tp:.2f}  Qty: {qty}")

                result = alpaca.place_market_order(
                    symbol="NAS100", direction="buy",
                    lots=qty, sl_price=sl, tp_price=tp,
                    comment="murphy_trend"
                )

                if result["success"]:
                    print(f"  Order platziert! Ticket: {result['ticket']}")
                    notifier.send_text(
                        f"BUY QQQ\n"
                        f"Entry: ${close:.2f}\n"
                        f"SL: ${sl:.2f}\n"
                        f"TP: ${tp:.2f}\n"
                        f"Qty: {qty} Aktien"
                    )
                else:
                    print(f"  Order fehlgeschlagen: {result.get('comment')}")

            elif signal == "sell" and len(positions) > 0:
                print(f"\n  *** EXIT SIGNAL -- schliesse Position ***")
                for p in positions:
                    alpaca.close_position(p.ticket)
                    print(f"  Position {p.ticket} geschlossen")

        except KeyboardInterrupt:
            print("\nBot gestoppt.")
            break
        except Exception as e:
            print(f"  Fehler: {e}")
            log.exception(e)

        print(f"  Naechster Scan in {scan_interval//60} Minuten...")
        time.sleep(scan_interval)


if __name__ == "__main__":
    run()