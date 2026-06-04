"""
run_backtest.py
===============
Entry point to run the full FTMO algo backtesting suite.

Usage:
    python run_backtest.py
    python run_backtest.py --symbol NAS100 --start 2022-01-01 --years 3
    python run_backtest.py --strategy best_six_months
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from backtesting.engine import Backtester, BacktestConfig
from risk.ftmo_guard import FTMOConfig
from strategies.breakout_retest import BreakoutRetestStrategy, BestSixMonthsMACD
from strategies.mean_reversion import (
    ZScoreReversionStrategy, RSI2Strategy,
    BollingerReversionStrategy, MeanReversionConfluence,
    add_mr_indicators,
)
from data.fetcher import add_basic_indicators
from data.data_manager import load as load_cached, cache_exists


def load_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Lädt aus lokalem Cache — fällt auf yfinance zurück falls kein Cache."""
    if cache_exists(symbol, "1d"):
        console.print(f"[green]✓ Cache gefunden fuer {symbol} — lade lokal[/green]")
        df = load_cached(symbol, "1d", start=start, end=end)
    else:
        console.print(f"[yellow]Kein Cache fuer {symbol} — lade via yfinance (einmalig)[/yellow]")
        console.print(f"  [dim]Tipp: python data/data_manager.py --download[/dim]")
        from data.fetcher import fetch_ohlcv
        df = fetch_ohlcv(symbol, start=start, end=end)
    return add_basic_indicators(df)

console = Console()


def print_results(results: dict, symbol: str) -> None:
    """Pretty-print backtest results to the terminal."""

    status_color = "green" if results.get("ftmo_passed") else "red" if results.get("ftmo_failed") else "yellow"
    status_text  = "✅ PASSED" if results.get("ftmo_passed") else "❌ FAILED" if results.get("ftmo_failed") else "⏳ IN PROGRESS"

    console.print(Panel(
        f"[bold]{symbol}[/bold]  |  {results.get('period', '')}  |  FTMO Challenge: [{status_color}]{status_text}[/{status_color}]",
        title="[bold blue]FTMO Backtest Results[/bold blue]",
        border_style="blue",
    ))

    table = Table(show_header=True, header_style="bold cyan", box=None, pad_edge=False)
    table.add_column("Metric",       style="dim", width=28)
    table.add_column("Value",        style="bold white")

    rows = [
        ("Total trades",       str(results.get("total_trades", 0))),
        ("Win rate",           results.get("win_rate", "—")),
        ("Profit factor",      str(results.get("profit_factor", "—"))),
        ("Total PnL (USD)",    f"${results.get('total_pnl_usd', 0):,.2f}"),
        ("Total PnL %",        results.get("total_pnl_pct", "—")),
        ("Avg win",            f"${results.get('avg_win_usd', 0):,.2f}"),
        ("Avg loss",           f"${results.get('avg_loss_usd', 0):,.2f}"),
        ("Max drawdown",       results.get("max_drawdown", "—")),
        ("Sharpe ratio",       str(results.get("sharpe_ratio", "—"))),
        ("TP exits",           str(results.get("tp_exits", 0))),
        ("SL exits",           str(results.get("sl_exits", 0))),
        ("Trade days",         str(results.get("trade_days", 0))),
    ]

    for label, val in rows:
        # Colour positive/negative PnL
        if "PnL" in label and "$" in str(val):
            amt = float(val.replace("$","").replace(",",""))
            color = "green" if amt >= 0 else "red"
            table.add_row(label, f"[{color}]{val}[/{color}]")
        elif "drawdown" in label.lower():
            table.add_row(label, f"[red]{val}[/red]")
        elif "win rate" in label.lower():
            pct = float(val.strip("%")) if "%" in val else 0
            color = "green" if pct >= 50 else "red"
            table.add_row(label, f"[{color}]{val}[/{color}]")
        else:
            table.add_row(label, val)

    console.print(table)

    # Show last 10 trades
    df_t = results.get("trades_df")
    if df_t is not None and len(df_t) > 0:
        console.print("\n[bold cyan]Last 10 trades:[/bold cyan]")
        last10 = df_t.tail(10)[[
            "entry", "exit", "direction", "pnl", "exit_reason", "almanac_score"
        ]].copy()
        last10["pnl"] = last10["pnl"].round(2)
        console.print(last10.to_string(index=False))


def run_multi_symbol_backtest(
    symbols: list[str],
    strategy_name: str,
    start: str,
    end: str,
    initial_balance: float = 100_000,
) -> list[dict]:
    """Run the same strategy across multiple symbols and compare."""
    results_all = []

    for sym in symbols:
        console.print(f"\n[yellow]→ Fetching data for {sym}...[/yellow]")
        try:
            df = load_data(sym, start, end)
        except Exception as e:
            console.print(f"[red]Failed to fetch {sym}: {e}[/red]")
            continue

        strategy = {
            "breakout_retest":  BreakoutRetestStrategy(),
            "best_six_months":  BestSixMonthsMACD(),
        }.get(strategy_name, BreakoutRetestStrategy())

        cfg = BacktestConfig(
            symbol=sym,
            start=start,
            end=end,
            initial_balance=initial_balance,
            ftmo=FTMOConfig(initial_balance=initial_balance),
        )

        bt = Backtester(strategy=strategy, config=cfg, df=df)
        results = bt.run()
        results["symbol"] = sym
        results_all.append(results)
        print_results(results, sym)

    return results_all


def main():
    parser = argparse.ArgumentParser(description="FTMO Algo Backtester")
    parser.add_argument("--symbol",   default="NAS100",          help="Symbol to backtest")
    parser.add_argument("--start",    default="2022-01-01",       help="Start date YYYY-MM-DD")
    parser.add_argument("--end",      default="2024-12-31",       help="End date YYYY-MM-DD")
    parser.add_argument("--balance",  default=100_000, type=float, help="Initial balance USD")
    parser.add_argument("--strategy", default="breakout_retest",
                        choices=["breakout_retest", "best_six_months"],
                        help="Strategy to backtest")
    parser.add_argument("--multi",    action="store_true",        help="Run all symbols")
    parser.add_argument("--plot",     action="store_true",        help="Show equity curve plot")
    args = parser.parse_args()

    if args.multi:
        symbols = ["NAS100", "GOLD", "EURUSD", "DAX"]
        run_multi_symbol_backtest(
            symbols=symbols,
            strategy_name=args.strategy,
            start=args.start,
            end=args.end,
            initial_balance=args.balance,
        )
        return

    # Single symbol run
    console.print(f"\n[yellow]→ Fetching {args.symbol} data ({args.start} → {args.end})...[/yellow]")
    try:
        df = load_data(args.symbol, args.start, args.end)
    except Exception as e:
        console.print(f"[red]Data fetch failed: {e}[/red]")
        sys.exit(1)

    console.print(f"[green]✓ {len(df)} bars loaded[/green]")

    strategy = {
        "breakout_retest": BreakoutRetestStrategy(),
        "best_six_months": BestSixMonthsMACD(),
    }[args.strategy]

    cfg = BacktestConfig(
        symbol=args.symbol,
        start=args.start,
        end=args.end,
        initial_balance=args.balance,
        ftmo=FTMOConfig(initial_balance=args.balance),
    )

    bt = Backtester(strategy=strategy, config=cfg, df=df)

    console.print("[yellow]→ Running backtest...[/yellow]")
    results = bt.run()

    print_results(results, args.symbol)

    if args.plot:
        bt.plot(results)


if __name__ == "__main__":
    main()
