"""
Multi-Timeframe Walk-Forward - Murphy V2 auf Gold
==================================================
Testet MurphyStrategyV2 auf allen verfuegbaren Gold-Timeframes:
  - XAUUSD 1H  (OANDA, 2019-2026, 43k Bars)
  - GLD  Daily (yfinance, 2018-2026)

Walk-Forward Konfiguration (Rolling):
  IS-Fenster: 60% der Daten
  OOS-Fenster: 20% der Daten
  Step: 20% der Daten
  Min Trades IS: 10

Output:
  - WFE, OOS Return, OOS MaxDD, OOS Trades pro TF
  - Vergleichstabelle aller Timeframes
  - CSV Export
"""

import sys
import pandas as pd
import numpy as np
from pathlib import Path

sys.path.insert(0, ".")

from data.fetcher import add_basic_indicators
from strategies.murphy_strategy_v2_atrcap import (
    MurphyStrategyV2AtrCap,
    MurphyStrategyV2_1H_AtrCap,
)
from strategies.murphy_strategy_v2 import (
    MurphyStrategyV2,
    MurphyStrategyV2_1H,
    add_murphy_indicators,
    add_session_column,
)
from backtesting.engine import Backtester, BacktestConfig
from backtesting.walk_forward import WalkForwardTester, WFConfig
from risk.ftmo_guard import FTMOConfig

CACHE  = Path("data/cache")
OUTPUT = Path("output")
OUTPUT.mkdir(parents=True, exist_ok=True)

# ── Hilfsfunktion: Daten vorbereiten ──────────────────────────────────

def prepare_df(path: Path, start: str = "2020-07-01",
               is_intraday: bool = False) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df.index = pd.to_datetime(df.index)
    if df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df = df[df.index >= start]
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[df["Close"] > 0]
    df = add_basic_indicators(df)
    df = add_murphy_indicators(df)
    if is_intraday:
        df = add_session_column(df)
    return df


# ── WF-Tester Subklasse fuer Murphy ────────────────────────────────────

class MurphyWFTester(WalkForwardTester):
    def _run_single(self, df_slice, params):
        try:
            strategy = self.strategy_cls(**params)
            bt = Backtester(strategy=strategy, config=self.bt_config, df=df_slice)
            return bt.run()
        except Exception:
            return None


# ── Timeframe Konfigurationen ─────────────────────────────────────────

CONFIGS = [
    {
        "name":       "XAUUSD 1H",
        "file":       "XAUUSD_1h_full.parquet",
        "pip_val":    1.0,
        "strategy":   MurphyStrategyV2_1H,
        "intraday":   True,
        "start":      "2020-07-01",
        # IS/OOS in Bars: 1H hat ~7 Bars/Tag
        # IS = 6 Monate = ~1260 Bars
        # OOS = 2 Monate = ~420 Bars
        "is_bars":    1260,
        "oos_bars":   420,
        "step_bars":  420,
        "min_trades": 8,
    },
    {
        "name":       "XAUUSD 1D (ATR Cap)",
        "file":       "XAUUSD_1d_full.parquet",
        "pip_val":    1.0,
        "strategy":   MurphyStrategyV2AtrCap,
        "intraday":   False,
        "start":      "2020-07-01",
        # IS = 12 Monate = ~252 Bars
        # OOS = 4 Monate = ~84 Bars
        "is_bars":    126,
        "oos_bars":   42,
        "step_bars":  42,
        "min_trades": 1,
    },
]

# ── Keine freien Parameter mehr - feste Strategie ─────────────────────
# MurphyStrategyV2 hat keine __init__-Parameter mehr
PARAM_GRID = {}   # leer = nur ein "Run" pro Fenster

print("=" * 68)
print("Multi-Timeframe Walk-Forward - Murphy V2 auf Gold")
print("=" * 68)

results_summary = []

for cfg in CONFIGS:
    name = cfg["name"]
    path = CACHE / cfg["file"]

    if not path.exists():
        print(f"\n[!]  {name}: {path.name} nicht gefunden - uebersprungen")
        continue

    print(f"\n{'─'*68}")
    print(f"  {name}")
    print(f"{'─'*68}")

    try:
        df = prepare_df(path, cfg["start"], cfg["intraday"])
    except Exception as e:
        print(f"  Fehler beim Laden: {e}")
        continue

    print(f"  Bars:    {len(df):,}")
    print(f"  Von:     {df.index[0].date()}")
    print(f"  Bis:     {df.index[-1].date()}")

    # Vollstaendiger Backtest (kein WF)
    bt_config = BacktestConfig(
        symbol=name,
        initial_balance=100_000,
        use_almanac_filter=False,
        pip_value_usd=cfg["pip_val"],
        risk_per_trade_pct=0.002,   # 0.20% -> ~$200 Risiko pro Trade bei $100k
        ftmo=FTMOConfig(
            initial_balance=100_000,
            min_rr_ratio=1.5,  # Minimum RRR - wir nutzen 2.0x, also ok
        ),
    )

    try:
        strategy_full = cfg["strategy"]()
        bt_full = Backtester(strategy=strategy_full, config=bt_config, df=df)
        r_full  = bt_full.run()
        if "error" not in r_full:
            print(f"\n  Vollstaendiger Backtest:")
            print(f"    Trades:  {r_full['total_trades']}")
            print(f"    WR:      {r_full['win_rate']}")
            print(f"    PnL:     {r_full['total_pnl_pct']}")
            print(f"    MaxDD:   {r_full['max_drawdown']}")
            print(f"    Sharpe:  {r_full['sharpe_ratio']}")
            print(f"    TP1:     {r_full.get('tp1_exits', 0)} Exits  TP2: {r_full.get('tp2_exits', 0)}  BE: {r_full.get('be_exits', 0)}  EOD: {r_full.get('eod_exits', 0)}  (TP1 hit: {r_full.get('tp1_hit_total', 0)})")

            # Exit Reason Breakdown
            trades_df = r_full['trades_df'].copy()
            exit_counts = trades_df['exit_reason'].value_counts()
            print(f"    Exit-Gruende:")
            for reason, count in exit_counts.items():
                avg_pnl = trades_df[trades_df['exit_reason']==reason]['pnl'].mean()
                print(f"      {reason:<8} {count:>4}x  Ø PnL: {avg_pnl:+.2f} USD")
            print()

            # Trade-Dauer Analyse
            trades_df = r_full['trades_df'].copy()
            trades_df['duration'] = (trades_df['exit'] - trades_df['entry']).dt.total_seconds() / 3600
            avg_dur   = trades_df['duration'].mean()
            med_dur   = trades_df['duration'].median()
            avg_win   = trades_df[trades_df['pnl'] > 0]['duration'].mean()
            avg_loss  = trades_df[trades_df['pnl'] <= 0]['duration'].mean()
            min_dur   = trades_df['duration'].min()
            max_dur   = trades_df['duration'].max()

            def fmt_dur(h):
                if pd.isna(h): return 'n/a'
                if h < 24:   return f'{h:.1f}h'
                return f'{h/24:.1f}d'

            print(f"    Trade-Dauer:")
            print(f"      Ø gesamt:   {fmt_dur(avg_dur)}  (Median: {fmt_dur(med_dur)})")
            print(f"      Ø Winner:   {fmt_dur(avg_win)}")
            print(f"      Ø Loser:    {fmt_dur(avg_loss)}")
            print(f"      Min/Max:    {fmt_dur(min_dur)} / {fmt_dur(max_dur)}")

            # EOD Trades Detail
            eod_trades = trades_df[trades_df['exit_reason'] == 'eod']
            if len(eod_trades) > 0:
                print(f"    EOD Trade Details:")
                for _, t in eod_trades.iterrows():
                    print(f"      {t['entry'].date()} -> {t['exit'].date()}  {t['direction']:4}  PnL: {t['pnl']:+.2f} USD  Dauer: {fmt_dur(t['duration'])}  ({t['exit_reason']})")
        else:
            print(f"  Backtest Fehler: {r_full['error']}")
    except Exception as e:
        print(f"  Backtest Exception: {e}")

    # Walk-Forward
    print(f"\n  Walk-Forward (IS={cfg['is_bars']} OOS={cfg['oos_bars']} Bars)...")

    try:
        class FixedMurphyWFTester(MurphyWFTester):
            """WF-Tester ohne Parameteroptimierung (feste Parameter)."""
            def _optimize(self, df_is):
                # Keine Optimierung - direkt beste (einzige) Param-Kombination
                return {}

        wf = FixedMurphyWFTester(
            df=df,
            strategy_cls=cfg["strategy"],
            param_grid=PARAM_GRID,
            bt_config=bt_config,
            wf_config=WFConfig(
                is_bars=cfg["is_bars"],
                oos_bars=cfg["oos_bars"],
                step_bars=cfg["step_bars"],
                min_is_trades=cfg["min_trades"],
            ),
        )
        wf_result = wf.run(verbose=False)

        if "error" not in wf_result:
            wfe = wf_result.get("wfe", None)
            wfe_str  = f"{wfe:.3f}" if wfe is not None else "n/a"
            wfe_flag = "[OK]" if wfe and wfe > 0.5 else "[!]"

            n_windows = len(wf_result["windows"]) if isinstance(wf_result["windows"], list) else int(wf_result["windows"])
            print(f"    Windows:    {n_windows}")
            print(f"    WFE:        {wfe_str} {wfe_flag}")
            print(f"    OOS Return: {wf_result['total_oos_return']}")
            print(f"    OOS MaxDD:  {wf_result['oos_max_dd']}")
            print(f"    OOS Trades: {wf_result['total_oos_trades']}")
            print(f"    Verdict:    {wf_result.get('verdict', 'n/a')}")

            results_summary.append({
                "Timeframe":   name,
                "Bars":        len(df),
                "WF_Windows":  int(wf_result["windows"]) if not isinstance(wf_result["windows"], list) else len(wf_result["windows"]),
                "WFE":         wfe_str,
                "OOS_Return":  str(wf_result["total_oos_return"]),
                "OOS_MaxDD":   str(wf_result["oos_max_dd"]),
                "OOS_Trades":  int(wf_result["total_oos_trades"]),
                "Verdict":     wf_result.get("verdict", "n/a"),
            })
        else:
            print(f"    {wf_result['error']}")
            results_summary.append({
                "Timeframe": name,
                "Bars": len(df),
                "WF_Windows": 0,
                "WFE": "n/a",
                "OOS_Return": "n/a",
                "OOS_MaxDD": "n/a",
                "OOS_Trades": 0,
                "Verdict": wf_result["error"],
            })

    except Exception as e:
        print(f"    WF Exception: {e}")
        import traceback; traceback.print_exc()

# ── Zusammenfassung ────────────────────────────────────────────────────
print(f"\n{'='*68}")
print("ZUSAMMENFASSUNG - Alle Timeframes")
print(f"{'='*68}")
print(f"{'TF':<16} {'Bars':>6} {'Win.':>5} {'WFE':>7} {'OOS Ret':>10} {'OOS DD':>8} {'Trades':>7}")
print("-" * 68)
for r in results_summary:
    print(
        f"{r['Timeframe']:<16} {r['Bars']:>6,} {r['WF_Windows']:>5} "
        f"{r['WFE']:>7} {r['OOS_Return']:>10} {r['OOS_MaxDD']:>8} "
        f"{r['OOS_Trades']:>7}"
    )

# CSV Export
if results_summary:
    df_out = pd.DataFrame(results_summary)
    out_path = OUTPUT / "murphy_multitf_wf_results.csv"
    df_out.to_csv(out_path, index=False)
    print(f"\nCSV: {out_path}")

print(f"{'='*68}")
print("Fertig.")
