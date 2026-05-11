import sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators, compute_adx
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig
from regime_strategy import load_vix, add_regime


class RangeOnlyStrategy(BaseStrategy):
    """
    Nur im Range-Regime handeln (ADX < 20, VIX 15-25).
    Mean Reversion: Z-Score + RSI2 + Bollinger.
    """

    def __init__(
        self,
        zscore_threshold: float = 1.5,
        rsi2_long:        float = 20.0,
        rsi2_short:       float = 80.0,
        bbw_max:          float = 0.05,
        cooldown:         int   = 5,
    ):
        self.zscore_threshold = zscore_threshold
        self.rsi2_long        = rsi2_long
        self.rsi2_short       = rsi2_short
        self.bbw_max          = bbw_max
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"

        row    = df.iloc[i]
        regime = int(row.get("regime", 2))

        # Nur im Range-Regime handeln
        if regime != 2:
            if self._position != 0:
                self._position = 0
            return "flat"

        needed = ["zscore_20", "rsi2", "sma200", "bb_upper", "bb_lower", "bbw"]
        for col in needed:
            if col not in df.columns or pd.isna(row.get(col)):
                return "flat"

        close  = float(row["Close"])
        z      = float(row["zscore_20"])
        rsi2   = float(row["rsi2"])
        sma200 = float(row["sma200"])
        bbw    = float(row["bbw"])
        bb_lo  = float(row["bb_lower"])
        bb_up  = float(row["bb_upper"])

        # Squeeze Filter: nur bei engen Bands
        if bbw > self.bbw_max:
            return "flat"

        # Long: mehrere Confluence
        long_score = 0
        if z < -self.zscore_threshold: long_score += 1
        if rsi2 < self.rsi2_long:      long_score += 1
        if close < bb_lo:              long_score += 1
        if close > sma200:             long_score += 1  # Aufwärtstrend

        # Short: mehrere Confluence
        short_score = 0
        if z > self.zscore_threshold:  short_score += 1
        if rsi2 > self.rsi2_short:     short_score += 1
        if close > bb_up:              short_score += 1
        if close < sma200:             short_score += 1  # Abwärtstrend

        if long_score >= 3 and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if short_score >= 3 and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"

        # Exit: Z-Score normalisiert
        if self._position == 1 and z > -0.3:
            self._position = 0; return "flat"
        if self._position == -1 and z < 0.3:
            self._position = 0; return "flat"

        return "flat"


print("Lade Daten...")
df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
df = add_mr_indicators(df)

print("Lade VIX...")
vix = load_vix(start="2021-01-01")
df  = add_regime(df, vix)

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    risk_per_trade_pct=0.01,
    ftmo=FTMOConfig(initial_balance=100_000),
)

# Verschiedene Parameter testen
configs = [
    ("Streng  (score>=3, z=1.5)", dict(zscore_threshold=1.5, rsi2_long=20, rsi2_short=80, bbw_max=0.05, cooldown=5)),
    ("Moderat (score>=3, z=1.2)", dict(zscore_threshold=1.2, rsi2_long=25, rsi2_short=75, bbw_max=0.07, cooldown=3)),
    ("Locker  (score>=2, z=1.0)", dict(zscore_threshold=1.0, rsi2_long=30, rsi2_short=70, bbw_max=0.10, cooldown=3)),
]

print()
print(f"{'Konfiguration':<35} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 75)

for name, params in configs:
    bt = Backtester(
        strategy=RangeOnlyStrategy(**params),
        config=cfg,
        df=df,
    )
    r = bt.run()
    if "error" not in r:
        print(
            f"{name:<35}"
            f"{r['total_trades']:>6}"
            f"{r['win_rate']:>8}"
            f"{r['total_pnl_pct']:>9}"
            f"{r['max_drawdown']:>8}"
            f"{r['sharpe_ratio']:>7}"
        )
    else:
        print(f"{name:<35} kein Trade")