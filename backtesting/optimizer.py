"""
Automatische Parameter-Optimierung
====================================
Kombiniert Grid-Search mit Walk-Forward-Validierung und
Overfitting-Erkennung. Inspiriert von RenTecs systematischem
Ansatz: keine Strategie wird live gehandelt ohne statistischen Beweis.

Pipeline:
  1. Grid-Search über alle Parameter-Kombinationen (IS-Daten)
  2. Top-N Kandidaten automatisch per Walk-Forward validieren
  3. Overfitting-Score berechnen (IS vs OOS Degradation)
  4. Robustheitsprüfung: Sensitivität gegenüber Parameteränderungen
  5. Finale Empfehlung mit Konfidenz-Level

Verwendung:
  python backtesting/optimizer.py --symbol NAS100 --strategy mr
  python backtesting/optimizer.py --symbol XAUUSD --strategy hybrid --timeframe 1h
"""

from __future__ import annotations

import sys
import time
import argparse
import logging
import warnings
import itertools
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent.parent))

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Parameter-Grids für jede Strategie
# ---------------------------------------------------------------------------

PARAM_GRIDS = {
    "breakout_retest": {
        "swing_lookback":   [10, 15, 20, 25],
        "retest_tolerance": [0.2, 0.3, 0.4, 0.5],
        "require_macd":     [True, False],
        "cooldown_bars":    [2, 3, 5],
    },
    "mean_reversion": {
        "zscore_window":    [15, 20, 30, 40],
        "zscore_threshold": [1.8, 2.0, 2.3, 2.5],
        "rsi_low":          [20, 25, 30],
        "rsi_high":         [70, 75, 80],
        "adx_threshold":    [20, 25, 30],
        "min_score":        [3, 4],
        "cooldown_bars":    [3, 5, 7],
    },
    "hybrid": {
        "mr_min_score":      [2, 3],
        "swing_lookback":    [10, 15, 20],
        "retest_tolerance":  [0.3, 0.4],
        "adx_threshold":     [20, 25, 30],
        "cooldown_bars":     [2, 3, 5],
    },
}

# Davey's Empfehlung: einfachere Strategien zuerst testen
# Maximale Parameter-Anzahl je Strategie (mehr = Overfitting-Risiko)
MAX_PARAMS = {
    "breakout_retest": 4,
    "mean_reversion":  5,
    "hybrid":          4,
}


# ---------------------------------------------------------------------------
# Ergebnis-Dataklassen
# ---------------------------------------------------------------------------

@dataclass
class OptimResult:
    """Ergebnis einer einzelnen Parameter-Kombination."""
    params:          dict
    is_sharpe:       float
    is_return:       float
    is_max_dd:       float
    is_trades:       int
    is_win_rate:     float
    oos_sharpe:      float = 0.0
    oos_return:      float = 0.0
    oos_max_dd:      float = 0.0
    oos_trades:      int   = 0
    wfe:             float = 0.0
    overfit_score:   float = 0.0   # 0 = kein Overfitting, 1 = stark überfit
    robustness:      float = 0.0   # 0–1, wie stabil bei Parameteränderungen
    rank:            int   = 0

    @property
    def is_valid(self) -> bool:
        """Mindestanforderungen für einen handelbaren Parametersatz."""
        return (
            self.is_trades >= 30 and
            self.oos_trades >= 8 and
            self.wfe >= 0.35 and
            self.oos_sharpe >= 0.3 and
            self.overfit_score < 0.6
        )

    @property
    def confidence(self) -> str:
        if self.wfe >= 0.6 and self.oos_sharpe >= 0.8 and self.overfit_score < 0.3:
            return "HOCH"
        if self.wfe >= 0.4 and self.oos_sharpe >= 0.4 and self.overfit_score < 0.5:
            return "MITTEL"
        if self.wfe >= 0.35:
            return "NIEDRIG"
        return "UNZUREICHEND"


@dataclass
class OptimReport:
    """Vollständiger Optimierungsbericht."""
    strategy:        str
    symbol:          str
    timeframe:       str
    total_combos:    int
    valid_results:   int
    best:            Optional[OptimResult]
    top5:            list[OptimResult] = field(default_factory=list)
    runtime_sec:     float = 0.0
    recommendation:  str = ""
    warnings:        list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Scoring-Funktion
# ---------------------------------------------------------------------------

def score_result(result: dict, min_trades: int = 30) -> float:
    """
    Kombinierter IS-Score: belohnt Qualität (Sharpe) und Quantität (Trades).
    Straft zu wenige Trades und hohen Drawdown.
    Davey: "Score muss Frequenz einbeziehen — seltene gute Trades beweisen nichts."
    """
    trades = result.get("total_trades", 0)
    if trades < min_trades:
        return -999.0

    sharpe = float(result.get("sharpe_ratio", 0) or 0)
    pnl_pct_str = result.get("total_pnl_pct", "0%")
    try:
        pnl = float(str(pnl_pct_str).strip("%")) / 100
    except Exception:
        pnl = 0.0

    max_dd_str = result.get("max_drawdown", "0%")
    try:
        dd = abs(float(str(max_dd_str).strip("%")) / 100)
    except Exception:
        dd = 1.0

    wr_str = result.get("win_rate", "50%")
    try:
        wr = float(str(wr_str).strip("%")) / 100
    except Exception:
        wr = 0.5

    pf = float(result.get("profit_factor", 1) or 1)

    # Composite score
    score = (
        sharpe * 2.0 +               # Hauptmetrik: risikoadjustierte Rendite
        np.sqrt(trades) * 0.1 +      # Frequenz (sqrt dämpft Overtrading)
        pnl * 10 +                   # Gesamtrendite
        (wr - 0.5) * 3.0 +           # Win Rate (Bonus über 50%)
        min(pf, 5.0) * 0.5 -         # Profit Factor (gedeckelt bei 5)
        dd * 5.0                     # Drawdown-Strafe
    )

    # FTMO-Bonus: Drawdown unter 8% (unser Sicherheitspuffer)
    if dd < 0.08:
        score += 1.0

    return float(score)


# ---------------------------------------------------------------------------
# Einzelner Backtest-Run (für Parallelisierung)
# ---------------------------------------------------------------------------

def _run_single(
    strategy_name: str,
    params: dict,
    df: pd.DataFrame,
    initial_balance: float = 100_000,
) -> tuple[dict, float]:
    """Führt einen einzelnen Backtest aus. Returns (result, score)."""
    try:
        from backtesting.engine import Backtester, BacktestConfig
        from risk.ftmo_guard import FTMOConfig

        strategy = _build_strategy(strategy_name, params)
        if strategy is None:
            return {}, -999.0

        cfg = BacktestConfig(
            symbol=str(df.index.name or "UNKNOWN"),
            initial_balance=initial_balance,
            use_almanac_filter=False,   # beim Optimieren deaktivieren
            ftmo=FTMOConfig(initial_balance=initial_balance),
        )

        bt = Backtester(strategy=strategy, config=cfg, df=df)
        result = bt.run()

        if "error" in result:
            return {}, -999.0

        sc = score_result(result)
        return result, sc

    except Exception as e:
        return {}, -999.0


def _build_strategy(name: str, params: dict):
    """Instanziiert eine Strategie mit gegebenen Parametern."""
    try:
        if name == "breakout_retest":
            from strategies.breakout_retest import BreakoutRetestStrategy
            return BreakoutRetestStrategy(**params)
        elif name == "mean_reversion":
            from strategies.mean_reversion import MeanReversionStrategy
            return MeanReversionStrategy(**params)
        elif name == "hybrid":
            from strategies.mean_reversion import HybridStrategy
            return HybridStrategy(**params)
        elif name == "best_six_months":
            from strategies.breakout_retest import BestSixMonthsMACD
            return BestSixMonthsMACD()
        else:
            log.error(f"Unbekannte Strategie: {name}")
            return None
    except Exception as e:
        log.debug(f"Strategy build failed ({name}, {params}): {e}")
        return None


# ---------------------------------------------------------------------------
# Haupt-Optimizer
# ---------------------------------------------------------------------------

class ParameterOptimizer:
    """
    Automatische Parameter-Optimierung mit Overfitting-Schutz.

    Ablauf:
      1. Grid-Search auf IS-Split (70% der Daten)
      2. Top-20 Kandidaten per Walk-Forward validieren
      3. Overfitting-Score + Robustheit berechnen
      4. Finale Rangliste und Empfehlung ausgeben
    """

    def __init__(
        self,
        strategy_name:   str,
        df:              pd.DataFrame,
        symbol:          str   = "UNKNOWN",
        timeframe:       str   = "1d",
        initial_balance: float = 100_000,
        is_split:        float = 0.70,    # 70% IS, 30% OOS für erste Selektion
        top_n_for_wf:    int   = 20,      # Top-N für Walk-Forward
        min_is_trades:   int   = 30,
        min_oos_trades:  int   = 8,
        wf_is_bars:      int   = 504,
        wf_oos_bars:     int   = 126,
        wf_step_bars:    int   = 63,
        max_workers:     int   = 1,       # >1 für Parallelisierung (Windows: Vorsicht)
        param_grid:      Optional[dict] = None,
        verbose:         bool  = True,
    ):
        self.strategy_name   = strategy_name
        self.df              = df
        self.symbol          = symbol
        self.timeframe       = timeframe
        self.initial_balance = initial_balance
        self.is_split        = is_split
        self.top_n_for_wf    = top_n_for_wf
        self.min_is_trades   = min_is_trades
        self.min_oos_trades  = min_oos_trades
        self.wf_is_bars      = wf_is_bars
        self.wf_oos_bars     = wf_oos_bars
        self.wf_step_bars    = wf_step_bars
        self.max_workers     = max_workers
        self.verbose         = verbose
        self.param_grid      = param_grid or PARAM_GRIDS.get(strategy_name, {})

    # ------------------------------------------------------------------
    # Öffentliche API
    # ------------------------------------------------------------------

    def run(self) -> OptimReport:
        """Führt die vollständige Optimierung durch."""
        t0 = time.time()

        # Daten splitten
        n      = len(self.df)
        is_end = int(n * self.is_split)
        is_df  = self.df.iloc[:is_end]
        oos_df = self.df.iloc[is_end:]

        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Optimierung: {self.strategy_name} | {self.symbol} {self.timeframe}")
            print(f"Daten: {len(self.df)} Bars | IS: {len(is_df)} | OOS: {len(oos_df)}")
            print(f"{'='*60}")

        # 1. Parameter-Kombinationen erstellen
        combos = list(self._all_combinations())
        total  = len(combos)

        if self.verbose:
            print(f"Parameter-Kombinationen: {total}")
            print(f"Geschätzte Laufzeit: {total * 0.05:.0f}s\n")

        # 2. Grid-Search auf IS-Daten
        if self.verbose:
            print("Phase 1: Grid-Search (In-Sample)...")

        is_results = self._grid_search(combos, is_df)

        # Top-N nach IS-Score sortieren
        is_results.sort(key=lambda x: x[1], reverse=True)
        top_candidates = [(r,s,p) for r,s,p in is_results if s > -900][:self.top_n_for_wf]

        if self.verbose:
            valid_is = sum(1 for _, s, _ in is_results if s > -900)
            print(f"  {valid_is}/{total} Kombinationen mit gültigen Ergebnissen")
            print(f"  Top-{len(top_candidates)} für Walk-Forward ausgewählt")

        if not top_candidates:
            return OptimReport(
                strategy=self.strategy_name, symbol=self.symbol,
                timeframe=self.timeframe, total_combos=total,
                valid_results=0, best=None,
                recommendation="Keine gültigen Ergebnisse — Parameter-Grid anpassen.",
                runtime_sec=time.time()-t0,
            )

        # 3. Walk-Forward Validierung der Top-Kandidaten
        if self.verbose:
            print(f"\nPhase 2: Walk-Forward Validierung ({len(top_candidates)} Kandidaten)...")

        optim_results = []
        for i, (is_result, is_score, params) in enumerate(top_candidates):
            if self.verbose and i % 5 == 0:
                print(f"  WF {i+1}/{len(top_candidates)}...", end="\r", flush=True)

            oor = self._walkforward_validate(params, is_result, is_score)
            if oor is not None:
                optim_results.append(oor)

        if self.verbose:
            print(f"  {len(optim_results)} Kandidaten durch Walk-Forward bestätigt")

        # 4. Robustheit messen
        if self.verbose:
            print("\nPhase 3: Robustheitsprüfung...")

        for oor in optim_results[:10]:
            oor.robustness = self._measure_robustness(oor.params, is_df)

        # 5. Overfitting-Score
        for oor in optim_results:
            oor.overfit_score = self._overfit_score(oor)

        # 6. Finale Rangliste (kombinierter Score)
        def final_score(r: OptimResult) -> float:
            return (
                r.oos_sharpe * 2.0 +
                r.wfe * 3.0 +
                r.robustness * 1.5 -
                r.overfit_score * 2.0 +
                (r.oos_return * 5 if r.oos_return > 0 else 0)
            )

        optim_results.sort(key=final_score, reverse=True)
        for i, r in enumerate(optim_results):
            r.rank = i + 1

        best  = optim_results[0] if optim_results else None
        top5  = optim_results[:5]
        valid = [r for r in optim_results if r.is_valid]

        runtime = time.time() - t0
        report  = OptimReport(
            strategy=self.strategy_name, symbol=self.symbol,
            timeframe=self.timeframe, total_combos=total,
            valid_results=len(valid), best=best, top5=top5,
            runtime_sec=runtime,
            recommendation=self._generate_recommendation(best, valid),
            warnings=self._generate_warnings(best, optim_results),
        )

        if self.verbose:
            self._print_report(report)

        return report

    # ------------------------------------------------------------------
    # Interne Methoden
    # ------------------------------------------------------------------

    def _all_combinations(self):
        """Generator über alle Parameter-Kombinationen."""
        keys   = list(self.param_grid.keys())
        values = [self.param_grid[k] for k in keys]
        for combo in itertools.product(*values):
            yield dict(zip(keys, combo))

    def _grid_search(
        self,
        combos: list[dict],
        df: pd.DataFrame,
    ) -> list[tuple]:
        """Grid-Search. Returns [(result, score, params), ...]."""
        results = []
        for i, params in enumerate(combos):
            if self.verbose and i % 50 == 0 and i > 0:
                pct = i / len(combos) * 100
                print(f"  {i}/{len(combos)} ({pct:.0f}%)...", end="\r", flush=True)

            result, score = _run_single(
                self.strategy_name, params, df, self.initial_balance
            )
            results.append((result, score, params))

        return results

    def _walkforward_validate(
        self,
        params:    dict,
        is_result: dict,
        is_score:  float,
    ) -> Optional[OptimResult]:
        """Führt Walk-Forward auf dem vollständigen Datensatz aus."""
        try:
            from backtesting.walk_forward import WalkForwardTester, WFConfig
            from backtesting.engine import BacktestConfig
            from risk.ftmo_guard import FTMOConfig

            strategy_cls = {
                "breakout_retest": _get_cls("BreakoutRetestStrategy"),
                "mean_reversion":  _get_cls("MeanReversionStrategy"),
                "hybrid":          _get_cls("HybridStrategy"),
            }.get(self.strategy_name)

            if strategy_cls is None:
                return None

            cfg = BacktestConfig(
                symbol=self.symbol, initial_balance=self.initial_balance,
                use_almanac_filter=False,
                ftmo=FTMOConfig(initial_balance=self.initial_balance),
            )

            # Einzelnes Param-Grid mit nur diesem Parametersatz
            single_grid = {k: [v] for k, v in params.items()}

            wf = WalkForwardTester(
                df=self.df,
                strategy_cls=strategy_cls,
                param_grid=single_grid,
                bt_config=cfg,
                wf_config=WFConfig(
                    is_bars=self.wf_is_bars,
                    oos_bars=self.wf_oos_bars,
                    step_bars=self.wf_step_bars,
                    min_is_trades=self.min_is_trades,
                ),
                anchored=False,
            )

            wf_result = wf.run(verbose=False)

            if "error" in wf_result:
                return None

            # IS-Metriken aus is_result extrahieren
            is_pnl_str = str(is_result.get("total_pnl_pct", "0%")).strip("%")
            is_pnl     = float(is_pnl_str) / 100 if is_pnl_str else 0.0
            is_dd_str  = str(is_result.get("max_drawdown", "0%")).strip("%")
            is_dd      = float(is_dd_str) / 100 if is_dd_str else 0.0
            is_wr_str  = str(is_result.get("win_rate", "50%")).strip("%")
            is_wr      = float(is_wr_str) / 100 if is_wr_str else 0.5

            oos_pnl_str = str(wf_result.get("total_oos_return", "0%")).strip("%")
            oos_pnl     = float(oos_pnl_str) / 100 if oos_pnl_str else 0.0
            oos_dd_str  = str(wf_result.get("oos_max_dd", "0%")).strip("%")
            oos_dd      = float(oos_dd_str) / 100 if oos_dd_str else 0.0

            wfe = float(wf_result.get("wfe", 0))

            return OptimResult(
                params=params,
                is_sharpe=float(is_result.get("sharpe_ratio", 0) or 0),
                is_return=is_pnl,
                is_max_dd=is_dd,
                is_trades=int(is_result.get("total_trades", 0)),
                is_win_rate=is_wr,
                oos_sharpe=float(wf_result.get("oos_sharpe", 0)),
                oos_return=oos_pnl,
                oos_max_dd=oos_dd,
                oos_trades=int(wf_result.get("total_oos_trades", 0)),
                wfe=wfe,
            )

        except Exception as e:
            log.debug(f"WF validation failed: {e}")
            return None

    def _measure_robustness(
        self,
        params: dict,
        df: pd.DataFrame,
        n_perturbations: int = 8,
    ) -> float:
        """
        Robustheit = wie stabil ist der Score wenn Parameter leicht variiert werden.
        Misst Sensitivität: robuste Parameter haben ähnliche Scores bei ±10% Variation.
        """
        base_result, base_score = _run_single(self.strategy_name, params, df, self.initial_balance)
        if base_score <= -900:
            return 0.0

        perturbed_scores = []
        numeric_params = {k: v for k, v in params.items() if isinstance(v, (int, float))}

        for key, val in list(numeric_params.items())[:4]:  # max 4 Parameter prüfen
            for factor in [0.85, 1.15]:
                new_params = params.copy()
                if isinstance(val, int):
                    new_val = max(1, int(round(val * factor)))
                else:
                    new_val = round(val * factor, 3)
                new_params[key] = new_val

                try:
                    _, sc = _run_single(self.strategy_name, new_params, df, self.initial_balance)
                    if sc > -900:
                        perturbed_scores.append(sc)
                except Exception:
                    pass

        if not perturbed_scores or base_score == 0:
            return 0.5

        avg_perturbed = np.mean(perturbed_scores)
        degradation   = (base_score - avg_perturbed) / (abs(base_score) + 1e-8)
        robustness    = float(np.clip(1.0 - degradation, 0.0, 1.0))
        return round(robustness, 3)

    def _overfit_score(self, r: OptimResult) -> float:
        """
        Overfitting-Score (0 = kein Overfitting, 1 = stark überfit).
        Misst wie stark IS vs OOS degradiert.
        """
        if r.is_sharpe <= 0:
            return 0.5
        sharpe_degrad = (r.is_sharpe - r.oos_sharpe) / (r.is_sharpe + 1e-8)
        if r.is_return > 0 and r.oos_return != 0:
            return_degrad = (r.is_return - r.oos_return) / (r.is_return + 1e-8)
        else:
            return_degrad = 0.5
        overfit = (sharpe_degrad * 0.6 + return_degrad * 0.4)
        return float(np.clip(overfit, 0.0, 1.0))

    def _generate_recommendation(
        self,
        best: Optional[OptimResult],
        valid: list[OptimResult],
    ) -> str:
        if best is None:
            return (
                "Keine gültigen Parameter gefunden. Mögliche Ursachen:\n"
                "  - Zu wenige historische Daten (mind. 3 Jahre nötig)\n"
                "  - Parameter-Grid zu eng — mehr Werte versuchen\n"
                "  - Strategie passt nicht zu diesem Symbol/Timeframe"
            )

        lines = [f"Beste Parameter: {best.params}"]
        lines.append(f"Konfidenz: {best.confidence}")
        lines.append(f"WFE: {best.wfe:.3f} | OOS Sharpe: {best.oos_sharpe:.2f} | Overfitting: {best.overfit_score:.2f}")

        if best.confidence in ("HOCH", "MITTEL"):
            lines.append("→ Bereit für Demo-Trading. 4–8 Wochen testen, dann FTMO.")
        elif best.confidence == "NIEDRIG":
            lines.append("→ Demo-Trading möglich, aber vorsichtig. Mehr Daten sammeln.")
        else:
            lines.append("→ Nicht empfohlen für Live-Trading. Walk-Forward Effizienz zu niedrig.")

        if len(valid) >= 3:
            lines.append(f"→ {len(valid)} weitere robuste Parametersätze gefunden — Ensemble möglich.")

        return "\n".join(lines)

    def _generate_warnings(
        self,
        best: Optional[OptimResult],
        all_results: list[OptimResult],
    ) -> list[str]:
        warnings_list = []
        if best is None:
            return warnings_list

        if best.is_trades < 50:
            warnings_list.append(
                f"Wenige IS-Trades ({best.is_trades}). Mehr Daten oder längere IS-Periode nötig."
            )
        if best.overfit_score > 0.5:
            warnings_list.append(
                f"Hohes Overfitting-Risiko ({best.overfit_score:.2f}). "
                "Weniger Parameter oder längere OOS-Validierung."
            )
        if best.wfe < 0.4:
            warnings_list.append(
                f"WFE {best.wfe:.3f} unter Empfehlung (0.40). "
                "Strategie möglicherweise instabil."
            )
        if best.robustness < 0.5:
            warnings_list.append(
                f"Niedrige Robustheit ({best.robustness:.2f}). "
                "Performance stark parameterabhängig — breites Optimum bevorzugen."
            )
        if len(all_results) < 5:
            warnings_list.append(
                "Wenige validierte Kombinationen. Parameter-Grid erweitern."
            )

        return warnings_list

    def _print_report(self, report: OptimReport) -> None:
        print(f"\n{'='*60}")
        print(f"OPTIMIERUNGSERGEBNIS — {report.strategy} | {report.symbol}")
        print(f"{'='*60}")
        print(f"Laufzeit:          {report.runtime_sec:.1f}s")
        print(f"Kombinationen:     {report.total_combos}")
        print(f"Gültige Ergebnisse:{report.valid_results}")
        print()

        if report.best:
            b = report.best
            print(f"BESTE PARAMETER:")
            for k, v in b.params.items():
                print(f"  {k:25s} = {v}")
            print()
            print(f"IS  Sharpe: {b.is_sharpe:.2f}  Return: {b.is_return:.2%}  MaxDD: {b.is_max_dd:.2%}  Trades: {b.is_trades}")
            print(f"OOS Sharpe: {b.oos_sharpe:.2f}  Return: {b.oos_return:.2%}  MaxDD: {b.oos_max_dd:.2%}  Trades: {b.oos_trades}")
            print(f"WFE: {b.wfe:.3f}  Overfitting: {b.overfit_score:.2f}  Robustheit: {b.robustness:.2f}")
            print(f"Konfidenz: {b.confidence}")
            print()

        print("EMPFEHLUNG:")
        print(report.recommendation)

        if report.warnings:
            print("\nWARNUNGEN:")
            for w in report.warnings:
                print(f"  ⚠ {w}")

        if len(report.top5) > 1:
            print(f"\nTOP 5 PARAMETER-SETS:")
            print(f"{'Rank':4} {'WFE':6} {'OOS Sharpe':10} {'Overfit':8} {'Trades':7} {'Konfidenz'}")
            print("-" * 55)
            for r in report.top5:
                print(f"  {r.rank:2}   {r.wfe:.3f}   {r.oos_sharpe:7.2f}     {r.overfit_score:.2f}   {r.oos_trades:5}   {r.confidence}")

        print(f"{'='*60}\n")


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------

def _get_cls(name: str):
    """Lädt eine Strategie-Klasse dynamisch."""
    try:
        if name in ("BreakoutRetestStrategy", "BestSixMonthsMACD"):
            from strategies.breakout_retest import BreakoutRetestStrategy, BestSixMonthsMACD
            return {"BreakoutRetestStrategy": BreakoutRetestStrategy,
                    "BestSixMonthsMACD": BestSixMonthsMACD}[name]
        if name in ("MeanReversionStrategy", "HybridStrategy"):
            from strategies.mean_reversion import MeanReversionStrategy, HybridStrategy
        return {"MeanReversionStrategy": MeanReversionStrategy,
                "HybridStrategy": HybridStrategy}[name]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Schnell-Optimierung für häufige Use-Cases
# ---------------------------------------------------------------------------

def quick_optimize(
    strategy: str,
    symbol:   str,
    timeframe: str = "1d",
    years:    int  = 5,
    verbose:  bool = True,
) -> OptimReport:
    """
    Convenience-Funktion: lädt Daten automatisch und optimiert.

    Beispiel:
        report = quick_optimize("mean_reversion", "NAS100")
        print(report.recommendation)
    """
    from data.data_manager import load
    from data.fetcher import add_basic_indicators

    print(f"Lade {symbol} {timeframe} Daten...")
    df = add_basic_indicators(load(symbol, timeframe))

    # Auf Jahre begrenzen
    cutoff = df.index[-1] - pd.DateOffset(years=years)
    df     = df[df.index >= cutoff]
    print(f"  {len(df)} Bars  ({df.index[0].date()} → {df.index[-1].date()})")

    optimizer = ParameterOptimizer(
        strategy_name=strategy,
        df=df,
        symbol=symbol,
        timeframe=timeframe,
        verbose=verbose,
    )
    return optimizer.run()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(message)s")

    parser = argparse.ArgumentParser(description="FTMO Bot — Parameter-Optimierung")
    parser.add_argument("--strategy",  default="mean_reversion",
                        choices=["breakout_retest","mean_reversion","hybrid","best_six_months"])
    parser.add_argument("--symbol",    default="NAS100")
    parser.add_argument("--timeframe", default="1d")
    parser.add_argument("--years",     default=5, type=int)
    parser.add_argument("--top-n",     default=20, type=int)
    parser.add_argument("--is-bars",   default=504, type=int)
    parser.add_argument("--oos-bars",  default=126, type=int)
    args = parser.parse_args()

    report = quick_optimize(
        strategy=args.strategy,
        symbol=args.symbol,
        timeframe=args.timeframe,
        years=args.years,
    )

    # Beste Parameter als copy-paste Code ausgeben
    if report.best:
        print("\nCopy-paste für run_backtest.py:")
        print(f"  params = {report.best.params}")
