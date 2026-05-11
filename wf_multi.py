import sys
import pandas as pd
import yfinance as yf
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig

CACHE = Path("data/cache")
CACHE = Path("data/cache")

TV_ONLY = {"NQ", "GC", "ES", "BTCUSD", "EURUSD", "GBPUSD", "USDJPY"}
BESTE_SYMBOLE = {
 "QQQ": 100.0,
    "NQ":  100.0,
    "GC":   10.0,
    "IWM": 100.0,
    "GLD":  10.0,
     "BTCUSD":   1.0,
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
    path = CACHE / f"{ticker}_1d.parquet"

    if ticker in TV_ONLY:
        if not path.exists():
            raise FileNotFoundError(f"Kein Cache fuer {ticker}")
        print(f"  TV Cache", end=" ")
        df = pd.read_parquet(path)
        df.index = df.index.normalize()
        df = df.dropna(subset=["Open","High","Low","Close"])
    else:
        print(f"  yfinance 16 Jahre", end=" ")
        raw = yf.download(ticker, start="2010-01-01", progress=False,
                          multi_level_index=False)
        if raw.empty:
            raise ValueError(f"Keine yfinance Daten fuer {ticker}")
        raw.columns = [c.capitalize() for c in raw.columns]
        raw.index.name = "Date"
        df = raw[["Open","High","Low","Close","Volume"]].dropna()

        # TV Cache anfuegen falls vorhanden
        if path.exists():
            df_td = pd.read_parquet(path)
            df_td.index = df_td.index.normalize()
            df_td = df_td[df_td.index > df.index[-1]]
            if len(df_td) > 0:
                df = pd.concat([df, df_td])
                df = df[~df.index.duplicated()].sort_index()

    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    print(f"{len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
    return df


param_grid = {
    "rsi_entry_cross":  [45.0, 50.0, 55.0],
    "stoch_max_entry":  [55.0, 60.0, 65.0],
    "require_momentum": [True, False],
    "cooldown":         [3, 5],
}

print("=" * 60)
print("Murphy Walk-Forward — Multi-Symbol")
print("=" * 60)

wfe_scores = []

for ticker, pip_val in BESTE_SYMBOLE.items():
    print(f"\n{ticker}:")
    df = load_symbol(ticker)

    cfg = BacktestConfig(
        symbol=ticker,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        risk_per_trade_pct=0.01,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    wf = WalkForwardTester(
        df=df,
        strategy_cls=MurphyTrendStrategy,
        param_grid=param_grid,
        bt_config=cfg,
        wf_config=WFConfig(
            is_bars=756,
            oos_bars=252,
            step_bars=126,
            min_is_trades=5,
        ),
    )

    results = wf.run(verbose=False)

    if "error" not in results:
        wfe = results["wfe"]
        wfe_scores.append(wfe)
        print(f"  WFE:        {wfe}")
        print(f"  OOS Return: {results['total_oos_return']}")
        print(f"  OOS MaxDD:  {results['oos_max_dd']}")
        print(f"  OOS Trades: {results['total_oos_trades']}")
        print(f"  Verdict:    {results['verdict']}")
    else:
        print(f"  Fehler: {results['error']}")

print()
print("=" * 60)
if wfe_scores:
    avg_wfe = sum(wfe_scores) / len(wfe_scores)
    print(f"Durchschnitt WFE: {avg_wfe:.3f}")
    print(f"Beste WFE:        {max(wfe_scores):.3f}")
    print(f"Schlechteste WFE: {min(wfe_scores):.3f}")