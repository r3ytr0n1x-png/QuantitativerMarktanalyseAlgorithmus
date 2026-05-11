import sys
import pandas as pd
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig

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

# Nur 2024 testen
df_2024 = df[df.index >= "2024-01-01"]
print(f"2024+ Bars: {len(df_2024)}")

# Teste verschiedene ATR-Multiplikatoren
print()
print(f"{'ATR Multi':>10} {'Trades':>7} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 55)

for atr_mult in [1.5, 2.0, 3.0, 4.0, 5.0]:
    # Patch den Backtester ATR-Multiplikator
    import backtesting.engine as eng
    orig = eng.BacktestConfig

    cfg = eng.BacktestConfig(
        symbol="NAS100",
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=100.0,
        risk_per_trade_pct=0.01,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    # Temporaer ATR-Multiplikator anpassen
    import backtesting.engine as engine_module
    original_try_open = engine_module.Backtester._try_open_trade

    def patched_try_open(self, direction, row, ts, df):
        import pandas as pd
        atr = float(row.get("ATR14", row["Close"] * 0.01))
        entry = float(row["Close"])
        sl_distance = atr * atr_mult
        tp_distance = sl_distance * 3.0
        if direction == "buy":
            sl = entry - sl_distance
            tp = entry + tp_distance
        else:
            sl = entry + sl_distance
            tp = entry - tp_distance

        equity = self.ftmo.current_equity
        risk_amt = equity * self.config.risk_per_trade_pct
        lots = risk_amt / (sl_distance * self.config.pip_value_usd)
        lots = round(max(0.01, min(lots, 10.0)), 2)

        from risk.ftmo_guard import FTMOViolationError
        try:
            check = self.ftmo.check_order(
                entry_price=entry, stop_loss=sl, take_profit=tp,
                lot_size=lots, direction=direction,
                trade_datetime=ts.to_pydatetime(),
            )
        except FTMOViolationError:
            return

        if not check["approved"]:
            return

        lots = check["recommended_lots"]
        entry += (self.config.spread_pips + self.config.slippage_pips) * 0.0001 * (1 if direction=="buy" else -1)

        from backtesting.engine import Trade
        self._open_trade = Trade(
            entry_time=ts, direction=direction, entry_price=entry,
            stop_loss=sl, take_profit=tp, lot_size=lots,
        )

    engine_module.Backtester._try_open_trade = patched_try_open

    bt = engine_module.Backtester(
        strategy=MurphyTrendStrategy(cooldown=5),
        config=cfg, df=df_2024,
    )
    r = bt.run()

    engine_module.Backtester._try_open_trade = original_try_open

    if "error" not in r:
        print(f"{atr_mult:>10.1f} {r['total_trades']:>7} {r['win_rate']:>7} "
              f"{r['total_pnl_pct']:>9} {r['max_drawdown']:>8} {r['sharpe_ratio']:>7}")
    else:
        print(f"{atr_mult:>10.1f}  kein Trade")