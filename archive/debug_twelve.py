import sys
import pandas as pd
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy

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


print("Lade Daten...")
df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
print()

# Signale zaehlen
strat = MurphyTrendStrategy(cooldown=5)
signals = [strat.generate_signal(df, i) for i in range(len(df))]
buys  = [(df.index[i], i) for i, s in enumerate(signals) if s == "buy"]
sells = [(df.index[i], i) for i, s in enumerate(signals) if s == "sell"]
print(f"Signale: {len(buys)} Longs  {len(sells)} Shorts")
print()

# Erste 5 Trades analysieren
print("Erste 5 Long-Signale:")
for ts, i in buys[:5]:
    row  = df.iloc[i]
    atr  = float(row.get("ATR14", row["Close"] * 0.01))
    close = float(row["Close"])
    sl   = close - atr * 1.5
    tp   = close + atr * 4.5
    print(f"  {ts.date()}  Close={close:.2f}  ATR={atr:.4f}  SL={sl:.2f}  TP={tp:.2f}  Dist={close-sl:.4f}")

# Vergleiche mit Alpaca-Daten
print()
print("Alpaca Daten zum Vergleich:")
try:
    df_alp = pd.read_parquet("data/cache/NAS100_1h.parquet")
    df_alp = add_basic_indicators(df_alp)
    df_alp = add_murphy_indicators(df_alp)
    last = df_alp.iloc[-1]
    print(f"  Close: {float(last['Close']):.2f}")
    print(f"  ATR14: {float(last['ATR14']):.4f}")
    strat2 = MurphyTrendStrategy(cooldown=5)
    sigs2 = [strat2.generate_signal(df_alp, i) for i in range(len(df_alp))]
    print(f"  Signale: {sigs2.count('buy')} Longs  {sigs2.count('sell')} Shorts")
except Exception as e:
    print(f"  {e}")