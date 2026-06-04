"""
Kombinierte Regime-Strategie
=============================
Regime 1 (Trend):    Murphy Trend auf GLD + EFA
Regime 2 (Range):    Mean Reversion Z-Score + Bollinger
Regime 3 (Crash):    Kein Trading
Regime 4 (Erholung): Aggressiv Long QQQ/IWM
"""

import sys
import pandas as pd
import yfinance as yf
import numpy as np
from pathlib import Path
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators, compute_adx
from strategies.breakout_retest import BaseStrategy
from backtesting.engine import Backtester, BacktestConfig, Trade
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig, FTMOViolationError

CACHE = Path("data/cache")


def get_vix_daily(start="2005-01-01") -> pd.Series:
    vix = yf.download("^VIX", start=start, progress=False,
                      multi_level_index=False)
    return vix["Close"].rename("vix")


def add_regime(df: pd.DataFrame, vix: pd.Series) -> pd.DataFrame:
    df = df.copy()
    vix_daily = vix.reindex(df.index, method="ffill")
    df["vix"] = vix_daily
    df["vix_ma20"] = df["vix"].rolling(20).mean()

    if "adx" not in df.columns:
        df["adx"] = compute_adx(df, 14)

    def classify(row):
        v = row.get("vix", 20)
        a = row.get("adx", 15)
        if pd.isna(v) or pd.isna(a):
            return 1
        if v > 30:
            return 0   # Crash
        if v > 25 and v < row.get("vix_ma20", 25):
            return 3   # Erholung
        if a > 25 and v < 22:
            return 1   # Trend
        return 2       # Range

    df["regime"] = df.apply(classify, axis=1)
    return df


class CombinedStrategy(BaseStrategy):
    """
    Regime-basiert:
      0 = Crash     → kein Trading
      1 = Trend     → Murphy Trend
      2 = Range     → Mean Reversion
      3 = Erholung  → aggressiv Long
    """

    def __init__(
        self,
        # Murphy Parameter
        rsi_entry_cross: float = 50.0,
        stoch_max_entry: float = 60.0,
        # Mean Reversion Parameter
        zscore_threshold: float = 1.5,
        # Gemeinsam
        cooldown: int = 5,
    ):
        self.rsi_entry_cross  = rsi_entry_cross
        self.stoch_max_entry  = stoch_max_entry
        self.zscore_threshold = zscore_threshold
        self.cooldown         = cooldown
        self._last_bar        = -999
        self._position        = 0

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        if i < 210 or i - self._last_bar < self.cooldown:
            return "flat"

        row    = df.iloc[i]
        regime = int(row.get("regime", 1))

        if regime == 0:
            # Crash: alle Positionen schliessen
            if self._position != 0:
                self._position = 0
            return "flat"

        if regime == 1:
            return self._murphy_signal(df, i)

        if regime == 2:
            return self._mean_reversion_signal(df, i)

        if regime == 3:
            return self._recovery_signal(df, i)

        return "flat"

    def _murphy_signal(self, df, i):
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

        trend_up   = close > sma50 > sma200
        trend_down = close < sma50 < sma200
        rsi_rec    = rsi_p < self.rsi_entry_cross and rsi >= self.rsi_entry_cross
        rsi_rej    = rsi_p > self.rsi_entry_cross and rsi <= self.rsi_entry_cross
        stoch_bull = (stk > std_) and (stk_p <= std_p) and stk < self.stoch_max_entry
        stoch_bear = (stk < std_) and (stk_p >= std_p) and stk > (100 - self.stoch_max_entry)
        mom_bull   = mom > 0 and mom > mom_p
        mom_bear   = mom < 0 and mom < mom_p

        if trend_up and (rsi_rec or stoch_bull) and mom_bull and self._position != 1:
            self._position = 1; self._last_bar = i; return "buy"
        if trend_down and (rsi_rej or stoch_bear) and mom_bear and self._position != -1:
            self._position = -1; self._last_bar = i; return "sell"
        if self._position == 1 and (rsi > 75 or close < sma50):
            self._position = 0; return "flat"
        if self._position == -1 and (rsi < 25 or close > sma50):
            self._position = 0; return "flat"
        return "flat"

    def _mean_reversion_signal(self, df, i):
        needed = ["zscore_20", "bb_lower", "bb_upper", "sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        close = float(row["Close"])
        z     = float(row["zscore_20"])
        bb_lo = float(row["bb_lower"])
        bb_up = float(row["bb_upper"])
        sma200 = float(row["sma200"])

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
        if self._position == 1 and z > 0.3:
            self._position = 0; return "flat"
        if self._position == -1 and z < -0.3:
            self._position = 0; return "flat"
        return "flat"

    def _recovery_signal(self, df, i):
        needed = ["rsi14", "sma50", "sma200"]
        for col in needed:
            if col not in df.columns or pd.isna(df[col].iloc[i]):
                return "flat"
        row   = df.iloc[i]
        prev  = df.iloc[i-1]
        close = float(row["Close"])
        rsi   = float(row["rsi14"])
        sma50  = float(row["sma50"])

        # Long wenn Preis ueber SMA50 dreht
        if (close > sma50 and float(prev["Close"]) <= float(prev["sma50"])
                and rsi > 40 and self._position != 1):
            self._position = 1; self._last_bar = i; return "buy"
        if self._position == 1 and rsi > 75:
            self._position = 0; return "flat"
        return "flat"


class CombinedBacktester(Backtester):
    """Breakeven + Trailing SL."""

    def _try_open_trade(self, direction, row, ts, df):
        atr   = float(row.get("ATR14", float(row["Close"]) * 0.005))
        entry = float(row["Close"])
        regime = int(row.get("regime", 1))

        # Erholung: engerer SL, aggressiver
        sl_mult = 1.0 if regime == 3 else 1.5
        tp_mult = sl_mult * 3.0

        sl = entry - atr * sl_mult if direction == "buy" else entry + atr * sl_mult
        tp = entry + atr * tp_mult if direction == "buy" else entry - atr * tp_mult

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

        self._open_trade = Trade(
            entry_time=ts, direction=direction,
            entry_price=entry, stop_loss=sl,
            take_profit=tp, lot_size=check["recommended_lots"],
        )

    def _check_exit(self, trade, high, low, close, ts):
        if not hasattr(trade, "be_set"):
            trade.be_set = False
            sl_dist = abs(trade.entry_price - trade.stop_loss)
            trade.atr = sl_dist * 0.5
            trade.be_trigger = (trade.entry_price + sl_dist
                                if trade.direction == "buy"
                                else trade.entry_price - sl_dist)

        if not trade.be_set:
            if trade.direction == "buy" and high >= trade.be_trigger:
                trade.stop_loss = trade.entry_price + 0.01
                trade.be_set = True
            elif trade.direction == "sell" and low <= trade.be_trigger:
                trade.stop_loss = trade.entry_price - 0.01
                trade.be_set = True

        if trade.be_set:
            if trade.direction == "buy":
                new_sl = high - trade.atr
                if new_sl > trade.stop_loss:
                    trade.stop_loss = new_sl
            else:
                new_sl = low + trade.atr
                if new_sl < trade.stop_loss:
                    trade.stop_loss = new_sl

        if trade.direction == "buy":
            if low <= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, ts,
                                  "be_exit" if trade.be_set else "sl")
                return True
            if high >= trade.take_profit:
                self._close_trade(trade, trade.take_profit, ts, "tp")
                return True
        else:
            if high >= trade.stop_loss:
                self._close_trade(trade, trade.stop_loss, ts,
                                  "be_exit" if trade.be_set else "sl")
                return True
            if low <= trade.take_profit:
                self._close_trade(trade, trade.take_profit, ts, "tp")
                return True
        return False


# ---------------------------------------------------------------------------
# Test auf GLD + QQQ
# ---------------------------------------------------------------------------

print("Lade Daten + VIX...")
vix = get_vix_daily(start="2005-01-01")

SYMBOLE = {
    "GLD": ("GLD",   10.0),
    "QQQ": ("QQQ",  100.0),
    "IWM": ("IWM",  100.0),
    "EFA": ("EFA",   10.0),
}

print()
print(f"{'Symbol':<8} {'Trades':>6} {'WR':>7} {'PnL':>9} {'MaxDD':>8} {'Sharpe':>7}")
print("=" * 50)

for ticker, (yf_ticker, pip_val) in SYMBOLE.items():
    path = CACHE / f"{ticker}_1d.parquet"
    if path.exists():
        df = pd.read_parquet(path)
        df.index = df.index.normalize()
    else:
        raw = yf.download(yf_ticker, start="2005-01-01", progress=False,
                          multi_level_index=False)
        raw.columns = [c.capitalize() for c in raw.columns]
        raw.index.name = "Date"
        df = raw[["Open","High","Low","Close","Volume"]].dropna()

    df = df[df.index >= "2005-01-01"]
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    df = add_mr_indicators(df)
    df = add_regime(df, vix)
    df_trend = df[df["regime"] == 1].copy()

    # Regime Verteilung
    reg_counts = df["regime"].value_counts().sort_index()
    names = {0:"Crash", 1:"Trend", 2:"Range", 3:"Erhol"}
    reg_str = " | ".join(f"{names.get(r,'?')}: {c}" for r, c in reg_counts.items())

    cfg = BacktestConfig(
        symbol=ticker,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=pip_val,
        risk_per_trade_pct=0.01,
        ftmo=FTMOConfig(initial_balance=100_000),
    )

    bt = CombinedBacktester(
        strategy=CombinedStrategy(cooldown=5),
        config=cfg, df=df,
    )
    r = bt.run()

    if "error" not in r:
        print(f"{ticker:<8}{r['total_trades']:>6}{r['win_rate']:>8}"
              f"{r['total_pnl_pct']:>9}{r['max_drawdown']:>8}{r['sharpe_ratio']:>7}")
        print(f"  Regime: {reg_str}")
    else:
        print(f"{ticker:<8} {r['error']}")