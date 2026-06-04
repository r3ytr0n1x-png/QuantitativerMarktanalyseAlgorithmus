import sys
import pandas as pd
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig, Trade
from risk.ftmo_guard import FTMOConfig, FTMOViolationError
from regime_strategy import load_vix, add_regime


class RangeV2Strategy(BaseStrategy):
    def __init__(self, zscore_threshold=1.2, bbw_max=0.30, cooldown=3):
        self.zscore_threshold = zscore_threshold
        self.bbw_max          = bbw_max
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"

        row    = df.iloc[i]
        regime = int(row.get("regime", 2))

        if regime != 2:
            if self._position != 0:
                self._position = 0
            return "flat"

        needed = ["zscore_20", "sma200", "bb_upper", "bb_lower"]
        for col in needed:
            if col not in df.columns or pd.isna(row.get(col)):
                return "flat"

        close  = float(row["Close"])
        z      = float(row["zscore_20"])
        sma200 = float(row["sma200"])
        bb_lo  = float(row["bb_lower"])
        bb_up  = float(row["bb_upper"])

        long_score = sum([
            z < -self.zscore_threshold,
            close < bb_lo,
            close > sma200,
        ])

        short_score = sum([
            z > self.zscore_threshold,
            close > bb_up,
            close < sma200,
        ])

        if long_score >= 2 and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if short_score >= 2 and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        if self._position == 1 and z > 0.5:
            self._position = 0; return "flat"
        if self._position == -1 and z < -0.5:
            self._position = 0; return "flat"

        return "flat"


print("Lade Daten...")
df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
df = add_mr_indicators(df)
vix = load_vix(start="2021-01-01")
df  = add_regime(df, vix)

print("Signal Check:")
strat_test = RangeV2Strategy(zscore_threshold=1.0, bbw_max=0.30, cooldown=3)
signals = [strat_test.generate_signal(df, i) for i in range(len(df))]
print(f"  Buy:  {signals.count('buy')}")
print(f"  Sell: {signals.count('sell')}")
print()

print("Signal Check:")
strat_test = RangeV2Strategy(zscore_threshold=1.0, bbw_max=0.30, cooldown=3)
signals = [strat_test.generate_signal(df, i) for i in range(len(df))]
print(f"  Buy:  {signals.count('buy')}")
print(f"  Sell: {signals.count('sell')}")
print()

# PnL Kalibrierung -- HIER EINFÜGEN
print("PnL Kalibrierung:")
print(f"  QQQ Preis:     ${df['Close'].mean():.2f}")
print(f"  ATR14 Mittel:  ${df['ATR14'].mean():.4f}")
print(f"  ATR14 %:       {df['ATR14'].mean()/df['Close'].mean()*100:.3f}%")
equity = 100_000
risk   = equity * 0.01
atr    = float(df["ATR14"].mean())
for pv in [1.0, 10.0, 100.0]:
    sl_dist = atr * 3.0
    lots = risk / (sl_dist * pv)
    pnl_per_atr = atr * lots * pv
    print(f"    pip_value={pv:6.1f}: lots={lots:.4f}  PnL/ATR=${pnl_per_atr:.2f}")
print()

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=1.0,
    risk_per_trade_pct=0.01,
    ftmo=FTMOConfig(initial_balance=100_000),
)

configs = [
    ("Streng  z=1.5", dict(zscore_threshold=1.5, bbw_max=0.30, cooldown=5)),
    ("Moderat z=1.2", dict(zscore_threshold=1.2, bbw_max=0.30, cooldown=3)),
    ("Locker  z=1.0", dict(zscore_threshold=1.0, bbw_max=0.30, cooldown=3)),
]

print(f"{'Konfiguration':<20} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 60)

for name, params in configs:
    bt = Backtester(
        strategy=RangeV2Strategy(**params),
        config=cfg, df=df,
    )
    r = bt.run()
    if "error" not in r:
        print(f"{name:<20}{r['total_trades']:>6}{r['win_rate']:>8}"
              f"{r['total_pnl_pct']:>9}{r['max_drawdown']:>8}{r['sharpe_ratio']:>7}")
    else:
        print(f"{name:<20} {r['error']}")