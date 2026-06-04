import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import numpy as np
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig, Trade
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig, FTMOViolationError

PLOT_DIR = Path("output")
PLOT_DIR.mkdir(exist_ok=True)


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


class MurphyBacktester(Backtester):
    """
    Erweiterter Backtester mit Daily ATR SL + Breakeven + Trailing SL
    """

    def _try_open_trade(self, direction, row, ts, df):
        i = df.index.get_loc(ts)
        if i < 26:
            return

        daily_high = df["High"].iloc[max(0, i-26):i].max()
        daily_low  = df["Low"].iloc[max(0, i-26):i].min()
        daily_atr  = daily_high - daily_low

        entry = float(row["Close"])
        sl_distance = daily_atr * 1.0
        tp_distance = sl_distance * 3.0

        if direction == "buy":
            sl = entry - sl_distance
            tp = entry + tp_distance
        else:
            sl = entry + sl_distance
            tp = entry - tp_distance

        sl_dist = abs(entry - sl)
        if sl_dist <= 0:
            return

        equity   = self.ftmo.current_equity
        risk_amt = equity * self.config.risk_per_trade_pct
        lots     = risk_amt / (sl_dist * self.config.pip_value_usd)
        lots     = round(max(0.01, min(lots, 10.0)), 2)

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
        self._open_trade = Trade(
            entry_time=ts, direction=direction,
            entry_price=entry, stop_loss=sl,
            take_profit=tp, lot_size=lots,
        )

    def _check_exit(self, trade, high, low, close, ts):
        # Initialisierung
        if not hasattr(trade, "be_set"):
            trade.be_set = False
            sl_dist = abs(trade.entry_price - trade.stop_loss)
            trade.atr = sl_dist * 0.5
            if trade.direction == "buy":
                trade.be_trigger = trade.entry_price + sl_dist
            else:
                trade.be_trigger = trade.entry_price - sl_dist

        # Breakeven setzen wenn 1:1 erreicht
        if not trade.be_set:
            if trade.direction == "buy" and high >= trade.be_trigger:
                trade.stop_loss = trade.entry_price + 0.01
                trade.be_set = True
            elif trade.direction == "sell" and low <= trade.be_trigger:
                trade.stop_loss = trade.entry_price - 0.01
                trade.be_set = True

        # Trailing SL ab Breakeven
        if trade.be_set:
            if trade.direction == "buy":
                new_sl = high - trade.atr
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl
            else:
                new_sl = low + trade.atr
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

        # Standard Exit
        if trade.direction == "buy":
            if low <= trade.stop_loss:
                reason = "be_exit" if trade.be_set else "sl"
                self._close_trade(trade, trade.stop_loss, ts, reason)
                return True
            if high >= trade.take_profit:
                self._close_trade(trade, trade.take_profit, ts, "tp")
                return True
        else:
            if high >= trade.stop_loss:
                reason = "be_exit" if trade.be_set else "sl"
                self._close_trade(trade, trade.stop_loss, ts, reason)
                return True
            if low <= trade.take_profit:
                self._close_trade(trade, trade.take_profit, ts, "tp")
                return True

        return False

print("Lade 5 Jahre QQQ 15min Daten...")
df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")

sig_test = MurphyTrendStrategy(cooldown=5)
signals  = [sig_test.generate_signal(df, i) for i in range(len(df))]
print(f"  Signale: {signals.count('buy')} Longs  {signals.count('sell')} Shorts")
print()

cfg = BacktestConfig(
    symbol="NAS100",
    initial_balance=100_000,
    use_almanac_filter=False,
    pip_value_usd=100.0,
    risk_per_trade_pct=0.01,    # 1% Risiko
    ftmo=FTMOConfig(
        initial_balance=100_000,
        daily_loss_limit_pct=-0.04,   # Standard FTMO Buffer
        max_dd_limit_pct=-0.08,       # Standard FTMO Buffer
    ),
)
# Vollstaendiger Backtest
print("Vollstaendiger Backtest mit Daily-ATR SL...")
bt = MurphyBacktester(
    strategy=MurphyTrendStrategy(rsi_entry_cross=50, stoch_max_entry=60,
                                  require_momentum=False, cooldown=5),
    config=cfg, df=df,
)
r = bt.run()
if "error" not in r:
    print(f"  Trades:  {r['total_trades']}")
    print(f"  WR:      {r['win_rate']}")
    print(f"  PnL:     {r['total_pnl_pct']}")
    print(f"  MaxDD:   {r['max_drawdown']}")
    print(f"  Sharpe:  {r['sharpe_ratio']}")
    print(f"  TP/SL:   {r['tp_exits']}/{r['sl_exits']}")
else:
    print(f"  {r['error']}")
print()

# Walk-Forward
print("Walk-Forward (IS=6Mo, OOS=3Mo)...")
param_grid = {
    "rsi_entry_cross":  [45.0, 50.0, 55.0],
    "stoch_max_entry":  [55.0, 60.0, 65.0],
    "require_momentum": [True, False],
    "cooldown":         [3, 5, 8],
}

class MurphyWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            strategy = MurphyTrendStrategy(**params)
            bt = MurphyBacktester(strategy=strategy, config=self.bt_config, df=df_slice)
            return bt.run()
        except Exception:
            return None

wf = MurphyWFTester(
    df=df,
    strategy_cls=MurphyTrendStrategy,
    param_grid=param_grid,
    bt_config=cfg,
    wf_config=WFConfig(
        is_bars=3276,
        oos_bars=1638,
        step_bars=546,
        min_is_trades=8,
    ),
)

results = wf.run(verbose=True)

if "error" not in results:
    print()
    print("=" * 55)
    print(f"WFE:        {results['wfe']}")
    print(f"OOS Sharpe: {results['oos_sharpe']}")
    print(f"OOS Return: {results['total_oos_return']}")
    print(f"OOS MaxDD:  {results['oos_max_dd']}")
    print(f"OOS Trades: {results['total_oos_trades']}")
    print(f"Verdict:    {results['verdict']}")
    print("=" * 55)

    eq   = results["combined_equity"]
    wins = results["windows"]
    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    axes[0].plot(eq.values, color="#3B8BD4", linewidth=1.5, label="OOS Equity")
    axes[0].axhline(100_000, color="gray",  linestyle="--", alpha=0.5)
    axes[0].axhline(110_000, color="green", linestyle=":",  alpha=0.7, label="+10% FTMO")
    axes[0].axhline(90_000,  color="red",   linestyle=":",  alpha=0.7, label="-10% FTMO")
    axes[0].set_title(
        f"QQQ 15min 5J WF Daily-ATR | WFE: {results['wfe']} | "
        f"Return: {results['total_oos_return']} | Sharpe: {results['oos_sharpe']}"
    )
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.2)
    x     = range(len(wins))
    is_r  = [w.is_return  * 100 for w in wins]
    oos_r = [w.oos_return * 100 for w in wins]
    axes[1].bar([i-0.2 for i in x], is_r,  0.4, label="IS %",  color="#3B8BD4", alpha=0.8)
    axes[1].bar([i+0.2 for i in x], oos_r, 0.4, label="OOS %", color="#1D9E75", alpha=0.8)
    axes[1].axhline(0, color="gray", linewidth=0.5)
    axes[1].set_xticks(list(x))
    axes[1].set_xticklabels([f"W{i+1}" for i in x], fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.2)
    plt.tight_layout()
    out = PLOT_DIR / "wf_twelve_final.png"
    plt.savefig(str(out), dpi=150)
    plt.close()
    print(f"Chart: {out.resolve()}")
else:
    print(f"Fehler: {results['error']}")

print()
print("WFE >= 0.6 -> Robust -> FTMO Challenge starten")
print("WFE >= 0.4 -> Borderline -> weiter optimieren")
print("WFE <  0.4 -> Overfit -> Parameter anpassen")