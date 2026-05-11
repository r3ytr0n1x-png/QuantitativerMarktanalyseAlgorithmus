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
from risk.ftmo_guard import FTMOState, FTMOConfig
from notifications.telegram_notifier import TelegramNotifier
from strategies.news_strategy import NewsFilter
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("gld_bot")

nf = NewsFilter(
    api_key=API_KEY,
    api_secret=API_SECRET,
    use_calendar=True,
    use_trump=True,
    use_alpaca_news=False,
)


class MurphyGLDStrategy(BaseStrategy):
    """
    Murphy Trend optimiert fuer GLD Daily.
    Beste Parameter: RSI=55, Stoch=70, CD=8
    WFE 3.206 — robustestes validiertes System.
    """
    def __init__(self, rsi_entry_cross=55.0, stoch_max_entry=70.0,
                 require_momentum=False, cooldown=8):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.require_momentum = require_momentum
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df, i):
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row  = df.iloc[i]; prev = df.iloc[i-1]
        close = float(row["Close"]); rsi = float(row["rsi14"])
        rsi_p = float(prev["rsi14"]); stk = float(row["stoch_k"])
        std_  = float(row["stoch_d"]); stk_p = float(prev["stoch_k"])
        std_p = float(prev["stoch_d"]); sma50 = float(row["sma50"])
        sma200 = float(row["sma200"]); mom = float(row["momentum10"])
        mom_p  = float(prev["momentum10"])

        trend_up   = close > sma50 > sma200
        trend_down = close < sma50 < sma200
        rsi_rec    = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rej    = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear = (stk < std_) and (stk_p >= std_p) and stk > (100-self.stoch_max_entry)
        mom_bull   = (mom > 0 and mom > mom_p) if self.require_momentum else True
        mom_bear   = (mom < 0 and mom < mom_p) if self.require_momentum else True

        if trend_up and (rsi_rec or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rej or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


def run():
    print("=" * 60)
    print("GLD Murphy Daily Bot")
    print("Strategie: Murphy Trend optimiert (RSI=55, Stoch=70)")
    print("WFE: 3.206 — validiert auf 16 Jahren")
    print("Laeuft einmal taeglich nach US Marktschluss")
    print("=" * 60)

    alpaca   = create_alpaca(API_KEY, API_SECRET, paper=True)
    strategy = MurphyGLDStrategy()
    ftmo     = FTMOState(config=FTMOConfig(initial_balance=100_000))
    notifier = TelegramNotifier()

    if not alpaca.connect():
        print("Verbindung fehlgeschlagen!")
        return

    acct = alpaca.account_info()
    print(f"Account: {acct.login}")
    print(f"Portfolio: ${acct.equity:,.2f}")
    print()

    # Daily Bot — einmal pro Tag nach Marktschluss
    scan_interval = 60 * 60 * 4  # 4 Stunden
    loop = 0

    while True:
        loop += 1
        now = datetime.now()
        print(f"\n[{now.strftime('%Y-%m-%d %H:%M')}] GLD Daily Scan #{loop}")

        if now.weekday() >= 5:
            print("  Wochenende — kein Trading")
            time.sleep(scan_interval)
            continue

        try:
            # GLD Daily Daten laden (letzte 500 Daily Bars)
            df = alpaca.get_ohlcv("GLD", "1D", bars=500)
            df = add_basic_indicators(df)
            df = add_murphy_indicators(df)

            last   = df.iloc[-1]
            close  = float(last["Close"])
            rsi    = float(last["rsi14"])
            sma200 = float(last["sma200"])
            sma50  = float(last["sma50"])

            print(f"  GLD: ${close:.2f}  "
                  f"RSI: {rsi:.1f}  "
                  f"SMA50: ${sma50:.2f}  "
                  f"SMA200: ${sma200:.2f}  "
                  f"Trend: {'UP' if close > sma200 else 'DOWN'}")

            signal    = strategy.generate_signal(df, len(df) - 1)
            positions = alpaca.get_open_positions("GLD")
            print(f"  Signal: {signal.upper()}  Positionen: {len(positions)}")

            for p in positions:
                print(f"    {'LONG' if p.type == 'buy' else 'SHORT'} "
                      f"{p.volume} GLD @ ${p.open_price:.2f}  "
                      f"PnL: ${p.profit:+.2f}")

            # FTMO Check
            ftmo.update_day(date.today())
            if ftmo.daily_loss_remaining <= 0:
                print("  FTMO: Tageslimit erreicht")
                time.sleep(scan_interval)
                continue

            # News Filter
            ok, reason = nf.should_trade("GLD", signal)
            if signal in ("buy", "sell") and not ok:
                print(f"  News Filter blockiert: {reason}")
                time.sleep(scan_interval)
                continue

            size_mult = nf.get_position_multiplier()

            # Long Entry
            if signal == "buy" and len(positions) == 0:
                atr  = float(last.get("ATR14", close * 0.01))
                sl   = close - atr * 2.0
                tp   = close + atr * 6.0
                risk = acct.equity * 0.005 * size_mult
                qty  = max(1, int(risk / (atr * 2.0)))

                print(f"\n  *** GLD BUY ***")
                print(f"  Entry: ${close:.2f}  SL: ${sl:.2f}  "
                      f"TP: ${tp:.2f}  Qty: {qty}  Mult: {size_mult}x")

                result = alpaca.place_market_order(
                    symbol="GLD", direction="buy",
                    lots=qty, sl_price=sl, tp_price=tp,
                    comment="murphy_gld_daily",
                )
                if result["success"]:
                    print(f"  ✅ Order platziert!")
                    notifier.send_text(
                        f"🥇 GLD Murphy BUY\n"
                        f"Entry: ${close:.2f}\n"
                        f"SL: ${sl:.2f}  TP: ${tp:.2f}\n"
                        f"Qty: {qty}  RSI: {rsi:.1f}"
                    )
                else:
                    print(f"  ❌ {result.get('comment')}")

            # Exit
            elif signal == "flat" and len(positions) > 0:
                print(f"\n  *** GLD EXIT ***")
                for p in positions:
                    alpaca.close_position(p.ticket)
                    print(f"  Position geschlossen")
                notifier.send_text(f"🔴 GLD EXIT Signal\nClose: ${close:.2f}")

        except KeyboardInterrupt:
            print("\nBot gestoppt.")
            break
        except Exception as e:
            print(f"  Fehler: {e}")
            log.exception(e)

        print(f"  Naechster Scan in {scan_interval//3600} Stunden...")
        time.sleep(scan_interval)


if __name__ == "__main__":
    run()