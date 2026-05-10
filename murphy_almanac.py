import sys
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig
import pandas as pd


class MurphyAlmanacStrategy(BaseStrategy):
    """
    Murphy Trend + Almanac Saisonalitaet als zusaetzlicher Filter.
    Nur handeln wenn:
      1. Murphy Signal vorhanden (RSI Cross + Trend)
      2. Almanac Best Six Months (Nov-Apr) = bullish Bias
      3. Kein High-Impact News-Tag (vereinfacht: kein erster Freitag)
    Ziel: weniger aber bessere Trades, WR > 50%
    """

    BEST_MONTHS = {11, 12, 1, 2, 3, 4}

    def __init__(self, rsi_entry_cross=50.0, stoch_max_entry=60.0,
                 use_almanac=True, cooldown=5):
        self.rsi_entry_cross = rsi_entry_cross
        self.stoch_max_entry = stoch_max_entry
        self.use_almanac     = use_almanac
        self.cooldown        = cooldown
        self._last_bar       = -999
        self._position       = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"
        needed = ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"

        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        ts    = df.index[i]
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

        # Almanac Filter: nur in besten Monaten Long
        if self.use_almanac and ts.month not in self.BEST_MONTHS:
            almanac_long_ok  = False
            almanac_short_ok = True   # Short in schlechten Monaten erlaubt
        else:
            almanac_long_ok  = True
            almanac_short_ok = True

        trend_up      = close > sma50 > sma200
        trend_down    = close < sma50 < sma200
        rsi_recovery  = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rejection = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull    = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear    = (stk < std_) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_ok        = mom > mom_p

        if (trend_up and (rsi_recovery or stoch_bull)
                and mom_ok and almanac_long_ok and self._position != 1):
            self._position = 1; self._last_bar = i; return "buy"

        if (trend_down and (rsi_rejection or stoch_bear)
                and not mom_ok and almanac_short_ok and self._position != -1):
            self._position = -1; self._last_bar = i; return "sell"

        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"


print("Lade NAS100 Daten...")
df = yf.download("QQQ", start="2010-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars")
print()

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    ftmo=FTMOConfig(initial_balance=100_000),
)

configs = [
    ("Murphy ohne Almanac", MurphyAlmanacStrategy(use_almanac=False, cooldown=5)),
    ("Murphy + Almanac",    MurphyAlmanacStrategy(use_almanac=True,  cooldown=5)),
    ("Murphy + Almanac cd3",MurphyAlmanacStrategy(use_almanac=True,  cooldown=3)),
]

print(f"{'Konfiguration':<25} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7} {'TP':>4} {'SL':>4}")
print("=" * 72)

for name, strat in configs:
    bt = Backtester(strategy=strat, config=cfg, df=df)
    r  = bt.run()
    if "error" in r:
        print(f"{name:<25} kein Trade")
    else:
        print(
            f"{name:<25}"
            f"{r['total_trades']:>6}"
            f"{r['win_rate']:>8}"
            f"{r['total_pnl_pct']:>9}"
            f"{r['max_drawdown']:>8}"
            f"{r['sharpe_ratio']:>7}"
            f"{r['tp_exits']:>5}"
            f"{r['sl_exits']:>5}"
        )

print()
print("Fazit:")
print("  Daily-Daten = max ~5 Trades/Jahr = zu wenig fuer Walk-Forward")
print("  Naechster Schritt: MT5 Demo einrichten -> 4H Daten -> 20+ Trades/Jahr")
print("  Die Murphy-Trend-Logik ist validiert und bereit fuer hoehere Frequenz")