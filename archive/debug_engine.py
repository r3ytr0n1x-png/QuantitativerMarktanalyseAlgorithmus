import sys
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig
import pandas as pd
import numpy as np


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
        rsi_recovery  = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        stoch_bull    = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        mom_bull      = (mom > 0 and mom > mom_p) if self.require_momentum else True

        if trend_up and (rsi_recovery or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"

        trend_down    = close < sma50 < sma200
        rsi_rejection = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bear    = (stk < std_) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_bear      = (mom < 0 and mom < mom_p) if self.require_momentum else True

        if trend_down and (rsi_rejection or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


print("Lade Daten...")
df = yf.download("QQQ", start="2010-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)

# Nur 2017 isolieren
df_2017 = df[(df.index >= "2016-01-01") & (df.index <= "2017-12-31")]
print(f"2016-2017: {len(df_2017)} Bars")

# Signale manuell zählen
strat = MurphyTrendStrategy(cooldown=5)
signals = [(df_2017.index[i], strat.generate_signal(df_2017, i))
           for i in range(len(df_2017))]
buys  = [(t, s) for t, s in signals if s == "buy"]
sells = [(t, s) for t, s in signals if s == "sell"]
print(f"Signale gesamt: {len(buys)} Longs  {len(sells)} Shorts")
print("Erste 5 Long-Signale:")
for t, s in buys[:5]:
    i = df_2017.index.get_loc(t)
    row = df_2017.iloc[i]
    atr = float(row.get("ATR14", row["Close"] * 0.01))
    print(f"  {t.date()}  Close={row['Close']:.2f}  ATR14={atr:.4f}  RSI={row['rsi14']:.1f}")

print()
print("Jetzt Backtester mit diesen Daten:")
cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    ftmo=FTMOConfig(initial_balance=100_000),
)

bt = Backtester(
    strategy=MurphyTrendStrategy(cooldown=5),
    config=cfg,
    df=df_2017,
)
r = bt.run()
print(f"Trades im Backtester: {r.get('total_trades', 0)}")
if "error" not in r and r["total_trades"] > 0:
    print(r["trades_df"][["entry","exit","direction","entry_price","exit_price",
                           "lot_size","pnl","exit_reason"]].to_string())
else:
    # Zeige was mit dem ersten Signal passiert
    print()
    print("Kein Trade -- untersuche ersten Entry:")
    if buys:
        t, _ = buys[0]
        i = df_2017.index.get_loc(t)
        row = df_2017.iloc[i]
        close = float(row["Close"])
        atr   = float(row.get("ATR14", close * 0.01))
        sl    = close - atr * 1.5
        tp    = close + atr * 1.5 * 3.0
        sl_dist = close - sl
        equity  = 100_000
        risk    = equity * 0.01
        sl_pips = sl_dist
        lots    = risk / (sl_pips * 100.0) if sl_pips > 0 else 0
        print(f"  Close:    {close:.4f}")
        print(f"  ATR14:    {atr:.4f}")
        print(f"  SL:       {sl:.4f}  (dist={sl_dist:.4f})")
        print(f"  TP:       {tp:.4f}")
        print(f"  Lots:     {lots:.4f}")
        print(f"  Risk$:    {sl_dist * lots * 100:.2f}")
        print()
        print("Wenn Lots sehr klein oder 0 -> Lot-Berechnung ist das Problem")
        print("Wenn SL sofort getroffen -> ATR zu gross fuer tagesbasierte Bars")