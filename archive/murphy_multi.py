import sys
import pandas as pd
import yfinance as yf
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")

SYMBOLE = {
    "QQQ":    100.0,
    "SPY":    100.0,
    "IWM":    100.0,
    "GLD":     10.0,
    "SLV":     10.0,
    "EFA":     10.0,
    "EEM":     10.0,
    "NQ":     100.0,
    "BTCUSD":   1.0,
    "EURUSD":  10.0,
    "GBPUSD":  10.0,
    "GC":      10.0,
    "ES":     100.0,
}

# Startjahr fuer Backtest (filter unrealistische alte Daten)
START_YEAR = "2003-01-01"
YFINANCE_TICKERS = {
    "QQQ": "QQQ", "SPY": "SPY", "IWM": "IWM",
    "GLD": "GLD", "SLV": "SLV", "EFA": "EFA", "EEM": "EEM",
}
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


def load_symbol(ticker: str) -> pd.DataFrame:
    # US ETFs -> yfinance (komplette History)
    if ticker in YFINANCE_TICKERS:
        print(f"  yfinance...", end=" ")
        raw = yf.download(YFINANCE_TICKERS[ticker], start="2000-01-01",
                          progress=False, multi_level_index=False)
        raw.columns = [c.capitalize() for c in raw.columns]
        raw.index.name = "Date"
        df = raw[["Open","High","Low","Close","Volume"]].dropna()
    else:
        # Futures/Crypto/Forex -> TradingView Cache
        path = CACHE / f"{ticker}_1d.parquet"
        if not path.exists():
            print(f"  nicht gefunden", end=" ")
            return None
        print(f"  TV Cache...", end=" ")
        df = pd.read_parquet(path)
        df.index = df.index.normalize()
        df = df.dropna(subset=["Open","High","Low","Close"])

    df = df[df.index >= START_YEAR]
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    print(f"{len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
    return df


print("=" * 70)
print("Murphy Multi-Symbol Backtest")
print(f"Start: {START_YEAR} | Risiko: 1% | Murphy Trend")
print("=" * 70)

results = []
total_pnl = 0

for ticker, pip_val in SYMBOLE.items():
    print(f"\n{ticker}:", end=" ")
    try:
        df = load_symbol(ticker)

        cfg = BacktestConfig(
            symbol=ticker,
            initial_balance=100_000,
            use_almanac_filter=False,
            pip_value_usd=pip_val,
            risk_per_trade_pct=0.01,
            ftmo=FTMOConfig(initial_balance=100_000),
        )

        bt = Backtester(
            strategy=MurphyTrendStrategy(
                rsi_entry_cross=50,
                stoch_max_entry=60,
                require_momentum=False,
                cooldown=5,
            ),
            config=cfg, df=df,
        )
        r = bt.run()

        if "error" not in r:
            pnl = float(r["total_pnl_pct"].strip("%"))
            total_pnl += pnl
            years = (df.index[-1] - df.index[0]).days / 365.25
            pnl_pa = pnl / years
            results.append({
                "ticker":   ticker,
                "bars":     len(df),
                "years":    round(years, 1),
                "trades":   r["total_trades"],
                "wr":       r["win_rate"],
                "pnl":      r["total_pnl_pct"],
                "pnl_pa":   round(pnl_pa, 2),
                "maxdd":    r["max_drawdown"],
                "sharpe":   r["sharpe_ratio"],
            })
        else:
            print(f"kein Trade")

    except Exception as e:
        print(f"Fehler: {e}")

print()
print("=" * 80)
print(f"{'Symbol':<10} {'Jahre':>5} {'Trades':>6} {'WR':>7} {'PnL':>9} {'p.a.':>7} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 80)

for r in sorted(results, key=lambda x: x["pnl_pa"], reverse=True):
    print(
        f"{r['ticker']:<10}"
        f"{r['years']:>5.0f}"
        f"{r['trades']:>6}"
        f"{r['wr']:>8}"
        f"{r['pnl']:>9}"
        f"{r['pnl_pa']:>+7.2f}%"
        f"{r['maxdd']:>8}"
        f"{r['sharpe']:>7}"
    )

print("=" * 80)
print(f"{'Gesamt PnL:':<45} {total_pnl:>+.2f}%")

trades_total = sum(r["trades"] for r in results)
years_avg    = sum(r["years"] for r in results) / len(results) if results else 1
print(f"{'Trades gesamt:':<45} {trades_total}")
print(f"{'Trades pro Jahr (Durchschnitt alle Symbole):':<45} {trades_total/years_avg:.0f}")