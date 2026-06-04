import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig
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


PLOT_DIR = Path("output")
PLOT_DIR.mkdir(exist_ok=True)

print("Lade NAS100 Daten (ab 2010 fuer SMA200 Warmup)...")
df = yf.download("QQQ", start="2010-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    ftmo=FTMOConfig(initial_balance=100_000),
)

# Vollständiger Backtest 2012-2026
print()
print("Vollständiger Backtest 2012-2026:")
bt = Backtester(
    strategy=MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60,
                                  require_momentum=False, cooldown=5),
    config=cfg,
    df=df,
)
r = bt.run()
print(f"  Trades:  {r['total_trades']}")
print(f"  WR:      {r['win_rate']}")
print(f"  PnL:     {r['total_pnl_pct']}")
print(f"  MaxDD:   {r['max_drawdown']}")
print(f"  Sharpe:  {r['sharpe_ratio']}")
print(f"  TP/SL:   {r['tp_exits']}/{r['sl_exits']}")

# Jahresweise (mit Warmup)
print()
print(f"{'Jahr':<6} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8}")
print("=" * 42)
for year in range(2013, 2026):
    # Wichtig: 1 Jahr Warmup mitgeben
    warmup = f"{year-1}-01-01"
    start  = f"{year}-01-01"
    end    = f"{year}-12-31"
    slice_df = df[df.index >= warmup].copy()
    slice_df = slice_df[slice_df.index <= end]

    bt_y = Backtester(
        strategy=MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60,
                                      require_momentum=False, cooldown=5),
        config=cfg,
        df=slice_df,
    )
    r_y = bt_y.run()
    if "error" in r_y:
        print(f"{year:<6} kein Trade")
        continue

    # Nur Trades aus dem Zieljahr zählen
    tdf = r_y["trades_df"]
    tdf["entry"] = pd.to_datetime(tdf["entry"])
    year_trades = tdf[tdf["entry"].dt.year == year]

    if len(year_trades) == 0:
        print(f"{year:<6} kein Trade (Warmup OK)")
        continue

    wins    = len(year_trades[year_trades["pnl"] > 0])
    wr      = wins / len(year_trades)
    pnl_sum = year_trades["pnl"].sum()
    pnl_pct = pnl_sum / 100_000 * 100
    max_dd  = year_trades["pnl"].cumsum().min() / 100_000 * 100
    marker  = " *" if pnl_pct < 0 else ""

    print(f"{year:<6} {len(year_trades):>6} {wr:>7.1%} {pnl_pct:>+8.2f}% {max_dd:>7.2f}%{marker}")

# Walk-Forward
print()
print("Walk-Forward Test...")
wf = WalkForwardTester(
    df=df,
    strategy_cls=MurphyTrendStrategy,
    param_grid={
        "rsi_entry_cross":  [45.0, 50.0, 55.0],
        "stoch_max_entry":  [55.0, 60.0, 65.0],
        "require_momentum": [True, False],
        "cooldown":         [3, 5],
    },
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
    print(f"  Windows:    {results['num_windows']}")
    print(f"  OOS Trades: {results['total_oos_trades']}")
    print(f"  WFE:        {results['wfe']}")
    print(f"  OOS Sharpe: {results['oos_sharpe']}")
    print(f"  OOS Return: {results['total_oos_return']}")
    print(f"  OOS MaxDD:  {results['oos_max_dd']}")
    print(f"  Verdict:    {results['verdict']}")

    # Chart
    eq = results["combined_equity"]
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(eq.values, color="#3B8BD4", linewidth=1.5, label="OOS Equity")
    ax.axhline(100_000, color="gray",  linestyle="--", alpha=0.5)
    ax.axhline(110_000, color="green", linestyle=":",  alpha=0.7, label="+10%")
    ax.axhline(90_000,  color="red",   linestyle=":",  alpha=0.7, label="-10%")
    ax.set_title(
        f"NAS100 Murphy OOS | WFE: {results['wfe']} | "
        f"Return: {results['total_oos_return']} | Sharpe: {results['oos_sharpe']}"
    )
    ax.legend(); ax.grid(True, alpha=0.2)
    out = PLOT_DIR / "wf_murphy_final.png"
    plt.tight_layout()
    plt.savefig(str(out), dpi=150)
    plt.close()
    print(f"  Chart: {out.resolve()}")
else:
    print(f"  Fehler: {results['error']}")