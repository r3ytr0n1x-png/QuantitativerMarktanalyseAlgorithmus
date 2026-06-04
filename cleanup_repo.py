"""
Repo Cleanup Script
====================
Verschiebt Debug/Test Dateien in einen archive/ Ordner.
Behalte nur produktionsrelevante Dateien sichtbar.

Führe dieses Script einmalig aus:
    py -3.12 cleanup_repo.py
"""

import shutil
from pathlib import Path

ROOT = Path(".")

# Dateien die ins Archiv verschoben werden (nicht löschen — nur verstecken)
ARCHIVE = [
    # Debug Dateien
    "debug_engine.py", "debug_regime.py", "debug_signals.py",
    "debug_twelve.py", "debug_twelve2.py",
    # Test Dateien (bleiben in tests/ Ordner)
    "test_alpaca.py", "test_alpaca_full.py", "test_architect.py",
    "test_candle.py", "test_murphy.py", "test_murphy2.py",
    "test_ttm.py", "test_ttm_engulfing.py", "test_twelve.py", "test_twelve2.py",
    # Download Skripte
    "download_massive.py", "download_massive_daily.py", "download_more.py",
    "download_multi.py", "download_qqq.py", "download_twelve_full.py",
    # Alte Versionen
    "engine(1).py", "run(1).py", "ttm_engulfing(1).py", "walk_forward(1).py",
    "README(3).md", "gitignore(2)", "gitignore(4)",
    # WF Experimente
    "wf_5jahre.py", "wf_gld_optimized.py", "wf_multi.py",
    "wf_murphy.py", "wf_tmm.py", "wf_twelve.py", "wf_twelve_final.py",
    "wf_alpaca.py",
    # Analyse Skripte
    "analyse_oos.py", "rr_analyse.py", "wr_analyse.py", "kalibrierung.py",
    "check_bbw.py", "check_massive.py", "convert_spy_csv.py",
    # Sonstiges
    "base.py", "backtest_final.py", "best_params_gld.py",
    "combined_strategy.py", "murphy_almanac.py", "murphy_multi.py",
    "multi_strategy.py", "optimize_per_symbol.py", "range_v2.py",
    "regime_only_range.py", "regime_strategy.py",
    "run_backtest.py", "run_murphy_multitf_wf.py",
    "ttm_squeeze.py", "news_filter.py", "alpaca_connector.py",
    "live_runner.py",
]

# Produktionsdateien die sichtbar bleiben
KEEP = [
    "run_alpaca.py",
    "run_gld_daily.py",
    "run_once.py",
    "run_once_gld.py",
    "import_tv_all.py",
    "requirements.txt",
    "README.md",
    ".gitignore",
    ".env.example",
    "__init__.py",
]

archive_dir = ROOT / "archive"
archive_dir.mkdir(exist_ok=True)

moved = 0
for filename in ARCHIVE:
    src = ROOT / filename
    if src.exists():
        dst = archive_dir / filename
        shutil.move(str(src), str(dst))
        print(f"  Moved: {filename}")
        moved += 1
    else:
        pass  # Already moved or doesn't exist

print(f"\nDone: {moved} files moved to archive/")
print("\nVisible production files:")
for f in sorted(ROOT.glob("*.py")):
    print(f"  {f.name}")
