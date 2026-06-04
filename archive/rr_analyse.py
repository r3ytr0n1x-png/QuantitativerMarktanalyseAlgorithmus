import sys
import pandas as pd
import numpy as np
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators
from regime_strategy import load_vix, add_regime

print("Lade Daten...")
df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
df = add_mr_indicators(df)
vix = load_vix(start="2021-01-01")
df  = add_regime(df, vix)

results = []

for i in range(210, len(df) - 100):
    row = df.iloc[i]
    if int(row.get("regime", 0)) != 2:
        continue

    close  = float(row["Close"])
    bb_lo  = float(row.get("bb_lower", close + 1))
    rsi14  = float(row.get("rsi14", 50))
    atr    = float(row.get("ATR14", close * 0.003))
    sma200 = float(row.get("sma200", close))

    # Bester Entry: bb + rsi
    if not (close < bb_lo and rsi14 < 35):
        continue

    # Zukunft simulieren
    future = df.iloc[i+1:i+101]
    if len(future) < 50:
        continue

    highs  = future["High"].values
    lows   = future["Low"].values
    closes = future["Close"].values

    results.append({
        "close":  close,
        "atr":    atr,
        "highs":  highs,
        "lows":   lows,
        "closes": closes,
    })

print(f"Analysierte Entries: {len(results)}")
print()

# Teste verschiedene SL und TP Kombinationen
print(f"{'SL (ATR)':>8} {'TP (ATR)':>8} {'RR':>5} {'Trades':>7} {'WR':>7} {'Exp/Trade':>10} {'Jahres PnL':>12}")
print("=" * 65)

for sl_mult in [1.0, 1.5, 2.0, 3.0]:
    for tp_mult in [1.0, 1.5, 2.0, 3.0, 4.0, 5.0]:
        wins = 0
        losses = 0
        total_gain = 0
        total_loss = 0

        for r in results:
            atr   = r["atr"]
            close = r["close"]
            sl    = close - atr * sl_mult
            tp    = close + atr * tp_mult

            hit_tp = False
            hit_sl = False

            for h, l in zip(r["highs"], r["lows"]):
                if l <= sl:
                    hit_sl = True
                    break
                if h >= tp:
                    hit_tp = True
                    break

            if hit_tp:
                wins += 1
                total_gain += atr * tp_mult
            elif hit_sl:
                losses += 1
                total_loss += atr * sl_mult
            else:
                # Timeout: Preis nach 100 Bars
                final = r["closes"][-1]
                if final > close:
                    wins += 1
                    total_gain += final - close
                else:
                    losses += 1
                    total_loss += close - final

        total = wins + losses
        if total == 0:
            continue

        wr  = wins / total
        avg_win  = total_gain / wins  if wins   > 0 else 0
        avg_loss = total_loss / losses if losses > 0 else 0
        expectancy = wr * avg_win - (1 - wr) * avg_loss

        # Jahres PnL Schätzung (292 Signale / 5 Jahre = ~58/Jahr)
        trades_per_year = 58
        jahres_pnl_pct  = expectancy * trades_per_year / 100_000 * 100  # grobe Schätzung

        rr = tp_mult / sl_mult

        if expectancy > 0:
            print(f"{sl_mult:>8.1f} {tp_mult:>8.1f} {rr:>5.1f} {total:>7} "
                  f"{wr:>7.1%} {expectancy:>10.4f} {jahres_pnl_pct:>11.1f}%")