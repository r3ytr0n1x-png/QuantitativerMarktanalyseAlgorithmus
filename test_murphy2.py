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

# Murphy's eigentliche Kernaussage:
# Handel MIT dem Trend, nutze Oszillatoren nur fuer Entry-Timing
# "The oscillator is only a secondary indicator subordinated to trend analysis"

class MurphyTrendStrategy(BaseStrategy):
    """
    Murphy Trend + Oszillator Timing (p.227):

    LONG Setup (alle Bedingungen noetig):
      1. Close > SMA50 > SMA200  (klarer Aufwaertstrend)
      2. RSI(14) zieht von unter 40 auf ueber 50 zurueck (Pullback beendet)
      3. Stochastic %K kreuzt %D nach oben unter 50  (Momentum dreht)
      4. Momentum(10) positiv und steigend  (Beschleunigung)

    SHORT Setup (umgekehrt):
      1. Close < SMA50 < SMA200  (klarer Abwaertstrend)
      2. RSI zieht von ueber 60 auf unter 50 zurueck
      3. Stochastic bear cross ueber 50
      4. Momentum negativ und fallend

    Exit: RSI ueber 70 (Long) oder unter 30 (Short)
    """

    def __init__(
        self,
        rsi_entry_cross: float = 50.0,
        stoch_max_entry: float = 60.0,
        require_momentum: bool = True,
        cooldown: int = 5,
    ):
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

        row    = df.iloc[i]
        prev   = df.iloc[i-1]
        close  = float(row["Close"])
        rsi    = float(row["rsi14"])
        rsi_p  = float(prev["rsi14"])
        stk    = float(row["stoch_k"])
        std    = float(row["stoch_d"])
        stk_p  = float(prev["stoch_k"])
        std_p  = float(prev["stoch_d"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])
        mom    = float(row["momentum10"])
        mom_p  = float(prev["momentum10"])

        # ── LONG ────────────────────────────────────────────────────
        trend_up = close > sma50 > sma200

        # RSI Pullback beendet: war unter 50, jetzt drueber (Erholung)
        rsi_recovery = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross

        # Stochastic bull cross unter 60
        stoch_bull = (stk > std) and (stk_p <= std_p) and stk < self.stoch_max_entry

        # Momentum positiv und steigend
        mom_bull = mom > 0 and mom > mom_p if self.require_momentum else True

        if trend_up and (rsi_recovery or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1
            self._last_bar = i
            return "buy"

        # ── SHORT ────────────────────────────────────────────────────
        trend_down = close < sma50 < sma200

        rsi_rejection = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross

        stoch_bear = (stk < std) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)

        mom_bear = mom < 0 and mom < mom_p if self.require_momentum else True

        if trend_down and (rsi_rejection or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1
            self._last_bar = i
            return "sell"

        # ── EXIT ─────────────────────────────────────────────────────
        if self._position == 1:
            # Exit Long: RSI overbought ODER Trend bricht
            if rsi > 75 or close < sma50:
                self._position = 0
                return "flat"

        if self._position == -1:
            # Exit Short: RSI oversold ODER Trend bricht
            if rsi < 25 or close > sma50:
                self._position = 0
                return "flat"

        return "flat"


print("Lade NAS100 Daten...")
df = yf.download("QQQ", start="2010-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
print()

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    ftmo=FTMOConfig(initial_balance=100_000),
)

configs = [
    ("RSI cross + Momentum",    MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60, require_momentum=True,  cooldown=5)),
    ("RSI cross kein Momentum", MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60, require_momentum=False, cooldown=5)),
    ("RSI 45 lockerer",         MurphyTrendStrategy(rsi_entry_cross=45, stoch_max_entry=65, require_momentum=False, cooldown=3)),
    ("RSI 55 konservativer",    MurphyTrendStrategy(rsi_entry_cross=55, stoch_max_entry=55, require_momentum=True,  cooldown=5)),
]

print(f"{'Konfiguration':<28} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7} {'TP':>4} {'SL':>4}")
print("=" * 75)

for name, strat in configs:
    bt = Backtester(strategy=strat, config=cfg, df=df)
    r  = bt.run()
    if "error" in r:
        print(f"{name:<28} kein Trade")
    else:
        print(
            f"{name:<28}"
            f"{r['total_trades']:>6}"
            f"{r['win_rate']:>8}"
            f"{r['total_pnl_pct']:>9}"
            f"{r['max_drawdown']:>8}"
            f"{r['sharpe_ratio']:>7}"
            f"{r['tp_exits']:>5}"
            f"{r['sl_exits']:>5}"
        )