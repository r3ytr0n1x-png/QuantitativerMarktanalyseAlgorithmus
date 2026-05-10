import sys
import os
from datetime import datetime, date
sys.path.insert(0, '.')

API_KEY    = os.getenv("ALPACA_KEY", "")
API_SECRET = os.getenv("ALPACA_SECRET", "")

from live.alpaca_connector import create_alpaca
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from risk.ftmo_guard import FTMOState, FTMOConfig
import pandas as pd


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


now = datetime.now()
print(f"Bot gestartet: {now.strftime('%Y-%m-%d %H:%M:%S')}")

# Wochenende prüfen
if now.weekday() >= 5:
    print("Wochenende -- kein Trading")
    sys.exit(0)

# Marktzeiten prüfen (US: 15:30-22:00 UTC)
if not (15 <= now.hour < 22):
    print(f"Ausserhalb Marktzeiten ({now.hour}:00 UTC) -- kein Trading")
    sys.exit(0)

# Verbinden
alpaca = create_alpaca(API_KEY, API_SECRET, paper=True)
if not alpaca.connect():
    print("Verbindung fehlgeschlagen")
    sys.exit(1)

acct = alpaca.account_info()
print(f"Portfolio: ${acct.equity:,.2f}  Cash: ${acct.balance:,.2f}")

# Daten laden
df = alpaca.get_ohlcv("NAS100", "M15", bars=500)
df = add_basic_indicators(df)
df = add_murphy_indicators(df)

last   = df.iloc[-1]
close  = float(last["Close"])
rsi    = float(last["rsi14"])
sma200 = float(last["sma200"])
print(f"QQQ: ${close:.2f}  RSI: {rsi:.1f}  Trend: {'UP' if close > sma200 else 'DOWN'}")

# Signal
strategy = MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60,
                                require_momentum=False, cooldown=5)
signal = strategy.generate_signal(df, len(df) - 1)
print(f"Signal: {signal.upper()}")

# Positionen
positions = alpaca.get_open_positions("NAS100")
print(f"Offene Positionen: {len(positions)}")
for p in positions:
    print(f"  {p.type.upper()} {p.volume} @ ${p.open_price:.2f}  PnL: ${p.profit:+.2f}")

# FTMO Guard
ftmo = FTMOState(config=FTMOConfig(initial_balance=100_000))
ftmo.update_day(date.today())

# Order ausführen
if signal == "buy" and len(positions) == 0:
    atr  = float(last.get("ATR14", close * 0.01))
    sl   = close - atr * 1.5
    tp   = close + atr * 4.5
    risk = acct.equity * 0.005
    qty  = max(1, int(risk / (atr * 1.5)))
    print(f"BUY: {qty} QQQ @ ${close:.2f}  SL: ${sl:.2f}  TP: ${tp:.2f}")
    result = alpaca.place_market_order(
        "NAS100", "buy", qty, sl, tp, "murphy_15min"
    )
    print(f"Order: {'OK' if result['success'] else 'FEHLER'} {result.get('ticket','')}")

elif signal == "sell" and len(positions) > 0:
    for p in positions:
        alpaca.close_position(p.ticket)
        print(f"Position geschlossen: {p.ticket}")

else:
    print("Kein Signal -- warte auf naechsten Scan")

print("Fertig.")