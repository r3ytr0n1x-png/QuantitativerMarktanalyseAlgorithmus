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
from strategies.ttm_squeeze import compute_ttm_squeeze, TTMSqueezeStrategy
from risk.ftmo_guard import FTMOState, FTMOConfig
from notifications.telegram_notifier import TelegramNotifier
from strategies.news_strategy import NewsFilter
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("alpaca_bot")

nf = NewsFilter(
    api_key=API_KEY,
    api_secret=API_SECRET,
    use_calendar=True,
    use_trump=True,
    use_alpaca_news=False,
)


def wait_for_candle_close(interval_minutes: int = 15) -> None:
    """Wartet bis zum naechsten 15min Kerzen-Close + 5 Sekunden Buffer."""
    now     = datetime.now()
    minutes = now.minute
    seconds = now.second

    next_close = ((minutes // interval_minutes) + 1) * interval_minutes

    if next_close >= 60:
        wait = (60 - minutes - 1) * 60 + (60 - seconds) + 5
    else:
        wait = (next_close - minutes - 1) * 60 + (60 - seconds) + 5

    next_time = (now + __import__('datetime').timedelta(seconds=wait)).strftime('%H:%M:%S')
    print(f"  Warte {wait//60}m {wait%60}s bis Kerzen-Close ({next_time})...")
    time.sleep(wait)


def run():
    print("=" * 60)
    print("FTMO Algo Bot -- Alpaca Paper Trading")
    print("Strategie 1: SP500 TTM Squeeze (15min) — WFE 0.923")
    print("News Filter: Fear&Greed + Calendar + Trump")
    print("Synchronisiert zu 15min Kerzen-Closes")
    print("=" * 60)

    alpaca   = create_alpaca(API_KEY, API_SECRET, paper=True)
    ftmo     = FTMOState(config=FTMOConfig(initial_balance=100_000))
    notifier = TelegramNotifier()

    ttm_strategy = TTMSqueezeStrategy(
        min_squeeze_bars=3,
        use_sma_filter=True,
        cooldown=5,
    )

    if not alpaca.connect():
        print("Verbindung fehlgeschlagen!")
        return

    acct = alpaca.account_info()
    print(f"Account: {acct.login}")
    print(f"Portfolio: ${acct.equity:,.2f}")
    print()

    # Erst auf naechsten Kerzen-Close warten
    print("Synchronisiere zu 15min Kerzen...")
    wait_for_candle_close(15)

    loop = 0

    while True:
        loop += 1
        now = datetime.now()
        print(f"\n[{now.strftime('%H:%M:%S')}] Scan #{loop} "
              f"(Kerze: {(now.minute//15)*15:02d}:00)")

        if now.weekday() >= 5:
            print("  Wochenende — kein Trading")
            wait_for_candle_close(15)
            continue

        try:
            # SP500 TTM Squeeze
            print("  [SP500 TTM Squeeze]")
            df_sp = alpaca.get_ohlcv("SPY", "M15", bars=500)
            df_sp = add_basic_indicators(df_sp)
            df_sp = add_murphy_indicators(df_sp)
            df_sp = compute_ttm_squeeze(df_sp)

            last_sp  = df_sp.iloc[-1]
            close_sp = float(last_sp["Close"])
            mom      = float(last_sp.get("momentum", 0))
            sq_on    = bool(last_sp.get("squeeze_on", False))

            print(f"    SPY: ${close_sp:.2f}  "
                  f"Mom: {mom:.3f}  "
                  f"Squeeze: {'ON 🔴' if sq_on else 'OFF 🟢'}")

            signal_sp    = ttm_strategy.generate_signal(df_sp, len(df_sp) - 1)
            positions_sp = alpaca.get_open_positions("SPY")
            print(f"    Signal: {signal_sp.upper()}  "
                  f"Positionen: {len(positions_sp)}")

            for p in positions_sp:
                print(f"      {'LONG' if p.type == 'buy' else 'SHORT'} "
                      f"{p.volume} @ ${p.open_price:.2f}  "
                      f"PnL: ${p.profit:+.2f}")

            # FTMO Check
            ftmo.update_day(date.today())
            if ftmo.daily_loss_remaining <= 0:
                print("    FTMO: Tageslimit — kein Trading")
            else:
                if signal_sp == "buy" and len(positions_sp) == 0:
                    ok, reason = nf.should_trade("SPY", "buy")
                    if not ok:
                        print(f"    News Filter: {reason}")
                    else:
                        size_mult = nf.get_position_multiplier()
                        atr  = float(last_sp.get("ATR14", close_sp * 0.01))
                        sl   = close_sp - atr * 2.0
                        tp   = close_sp + atr * 6.0
                        risk = acct.equity * 0.005 * size_mult
                        qty  = max(1, int(risk / (atr * 2.0)))

                        print(f"\n    *** SP500 BUY ***")
                        print(f"    Entry: ${close_sp:.2f}  "
                              f"SL: ${sl:.2f}  TP: ${tp:.2f}  "
                              f"Qty: {qty}  Mult: {size_mult}x")

                        result = alpaca.place_market_order(
                            symbol="SPY", direction="buy",
                            lots=qty, sl_price=sl, tp_price=tp,
                            comment="ttm_squeeze",
                        )
                        if result["success"]:
                            print(f"    ✅ Order platziert!")
                            notifier.send_text(
                                f"🟢 SP500 BUY\n"
                                f"Entry: ${close_sp:.2f}\n"
                                f"SL: ${sl:.2f}  TP: ${tp:.2f}\n"
                                f"Qty: {qty}  Mult: {size_mult}x"
                            )
                        else:
                            print(f"    ❌ {result.get('comment')}")

                elif signal_sp == "flat" and len(positions_sp) > 0:
                    print(f"\n    *** SP500 EXIT ***")
                    for p in positions_sp:
                        alpaca.close_position(p.ticket)
                        print(f"    Position geschlossen")
                    notifier.send_text(
                        f"🔴 SP500 EXIT\nClose: ${close_sp:.2f}"
                    )

            # News Status
            fg    = nf.get_fear_greed().get("score", 50)
            mult  = nf.get_position_multiplier()
            bl, r = nf.calendar.is_blackout()
            print(f"\n  [News] F&G: {fg:.0f}  "
                  f"Mult: {mult}x  "
                  f"{'⚠️ ' + r if bl else '✅ Frei'}")

        except KeyboardInterrupt:
            print("\nBot gestoppt.")
            break
        except Exception as e:
            print(f"  Fehler: {e}")
            log.exception(e)

        # Warte bis zum naechsten Kerzen-Close
        wait_for_candle_close(15)


if __name__ == "__main__":
    run()
    print("=" * 60)
    print("FTMO Algo Bot -- Alpaca Paper Trading")
    print("Strategie 1: SP500 TTM Squeeze (15min) — WFE 0.923")
    print("Strategie 2: QQQ Murphy Trend (15min)  — Paper Test")
    print("News Filter: Fear&Greed + Calendar + Trump")
    print("=" * 60)

    alpaca   = create_alpaca(API_KEY, API_SECRET, paper=True)
    ftmo     = FTMOState(config=FTMOConfig(initial_balance=100_000))
    notifier = TelegramNotifier()

    # Strategien
    ttm_strategy    = TTMSqueezeStrategy(
        min_squeeze_bars=3,
        use_sma_filter=True,
        cooldown=5,
    )

    if not alpaca.connect():
        print("Verbindung fehlgeschlagen!")
        return

    acct = alpaca.account_info()
    print(f"Account: {acct.login}")
    print(f"Portfolio: ${acct.equity:,.2f}")
    print()

    scan_interval = 60 * 15
    loop = 0

    while True:
        loop += 1
        now = datetime.now()
        print(f"\n[{now.strftime('%H:%M:%S')}] Scan #{loop}")

        # US Markt offen? Mo-Fr 15:30-22:00 UTC
        if now.weekday() >= 5:
            print("  Wochenende — kein Trading")
            time.sleep(scan_interval)
            continue

        try:
            # -------------------------------------------------------
            # Strategie 1: SP500 TTM Squeeze
            # -------------------------------------------------------
            print("  [SP500 TTM Squeeze]")
            df_sp = alpaca.get_ohlcv("SPY", "M15", bars=500)
            df_sp = add_basic_indicators(df_sp)
            df_sp = add_murphy_indicators(df_sp)
            df_sp = compute_ttm_squeeze(df_sp)

            last_sp  = df_sp.iloc[-1]
            close_sp = float(last_sp["Close"])
            mom      = float(last_sp.get("momentum", 0))
            sq_on    = bool(last_sp.get("squeeze_on", False))

            print(f"    SPY: ${close_sp:.2f}  "
                  f"Momentum: {mom:.3f}  "
                  f"Squeeze: {'ON' if sq_on else 'OFF'}")

            signal_sp   = ttm_strategy.generate_signal(df_sp, len(df_sp) - 1)
            positions_sp = alpaca.get_open_positions("SPY")
            print(f"    Signal: {signal_sp.upper()}  "
                  f"Positionen: {len(positions_sp)}")

            # FTMO Check
            ftmo.update_day(date.today())
            if ftmo.daily_loss_remaining <= 0:
                print("    FTMO: Tageslimit — kein Trading")
            else:
                if signal_sp == "buy" and len(positions_sp) == 0:
                    ok, reason = nf.should_trade("SPY", "buy")
                    if not ok:
                        print(f"    News Filter: {reason}")
                    else:
                        size_mult = nf.get_position_multiplier()
                        atr  = float(last_sp.get("ATR14", close_sp * 0.01))
                        sl   = close_sp - atr * 2.0
                        tp   = close_sp + atr * 6.0
                        risk = acct.equity * 0.005 * size_mult
                        qty  = max(1, int(risk / (atr * 2.0)))

                        print(f"\n    *** SP500 BUY ***")
                        print(f"    Entry: ${close_sp:.2f}  "
                              f"SL: ${sl:.2f}  TP: ${tp:.2f}  "
                              f"Qty: {qty}  Mult: {size_mult}x")

                        result = alpaca.place_market_order(
                            symbol="SPY", direction="buy",
                            lots=qty, sl_price=sl, tp_price=tp,
                            comment="ttm_squeeze",
                        )
                        if result["success"]:
                            print(f"    ✅ Order platziert!")
                            notifier.send_text(
                                f"🟢 SP500 BUY Signal\n"
                                f"Entry: ${close_sp:.2f}\n"
                                f"SL: ${sl:.2f}  TP: ${tp:.2f}\n"
                                f"Qty: {qty}  SizeMult: {size_mult}x\n"
                                f"Momentum: {mom:.3f}"
                            )
                        else:
                            print(f"    ❌ {result.get('comment')}")

                elif signal_sp == "flat" and len(positions_sp) > 0:
                    print(f"\n    *** SP500 EXIT ***")
                    for p in positions_sp:
                        alpaca.close_position(p.ticket)
                        print(f"    Position geschlossen")

            # -------------------------------------------------------
            # News Filter Status
            # -------------------------------------------------------
            fg_score = nf.get_fear_greed().get("score", 50)
            mult     = nf.get_position_multiplier()
            blackout, reason = nf.calendar.is_blackout()
            print(f"\n  [News Filter]")
            print(f"    Fear&Greed: {fg_score:.0f}  "
                  f"Mult: {mult}x  "
                  f"Blackout: {'⚠️ ' + reason if blackout else '✅ Frei'}")

        except KeyboardInterrupt:
            print("\nBot gestoppt.")
            break
        except Exception as e:
            print(f"  Fehler: {e}")
            log.exception(e)

        print(f"\n  Naechster Scan in {scan_interval//60} Minuten...")
        time.sleep(scan_interval)


if __name__ == "__main__":
    run()