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

# Nur Range-Regime
range_df = df[df["regime"] == 2].copy()
print(f"Range Bars: {len(range_df)}")
print()

# Analysiere was NACH einem Signal passiert
# Long Signal -> was macht der Preis in den naechsten N Bars?

results = []

for i in range(210, len(df) - 50):
    row = df.iloc[i]
    if int(row.get("regime", 0)) != 2:
        continue

    z      = float(row.get("zscore_20", 0))
    close  = float(row["Close"])
    sma200 = float(row.get("sma200", close))
    bb_lo  = float(row.get("bb_lower", close))
    bb_up  = float(row.get("bb_upper", close))
    rsi14  = float(row.get("rsi14", 50))
    atr    = float(row.get("ATR14", close * 0.003))

    # Long Bedingungen einzeln
    cond_z    = z < -1.2
    cond_bb   = close < bb_lo
    cond_sma  = close > sma200
    cond_rsi  = rsi14 < 35

    if not (cond_z or cond_bb):
        continue

    score = sum([cond_z, cond_bb, cond_sma, cond_rsi])

    # Zukunft: was passiert in den naechsten 4, 8, 16, 26 Bars
    future = df.iloc[i+1:i+27]
    if len(future) < 26:
        continue

    sl = close - atr * 3.0
    tp = close + atr * 3.0

    # Simuliere SL/TP
    hit_tp = False
    hit_sl = False
    bars_to_exit = 0

    for j, (_, frow) in enumerate(future.iterrows()):
        if frow["Low"] <= sl:
            hit_sl = True
            bars_to_exit = j + 1
            break
        if frow["High"] >= tp:
            hit_tp = True
            bars_to_exit = j + 1
            break

    if not hit_tp and not hit_sl:
        # Kein Exit in 26 Bars
        final_price = float(future["Close"].iloc[-1])
        hit_tp = final_price > close
        bars_to_exit = 26

    results.append({
        "score":        score,
        "cond_z":       cond_z,
        "cond_bb":      cond_bb,
        "cond_sma":     cond_sma,
        "cond_rsi":     cond_rsi,
        "win":          hit_tp,
        "bars":         bars_to_exit,
    })

df_r = pd.DataFrame(results)
print(f"Analysierte Signale: {len(df_r)}")
print()

# Win-Rate nach Score
print("Win-Rate nach Confluence Score:")
for s in sorted(df_r["score"].unique()):
    subset = df_r[df_r["score"] == s]
    wr = subset["win"].mean()
    print(f"  Score {s}: {len(subset):4d} Signale | WR: {wr:.1%}")

print()
print("Win-Rate nach Einzel-Bedingung:")
for cond in ["cond_z", "cond_bb", "cond_sma", "cond_rsi"]:
    subset = df_r[df_r[cond]]
    if len(subset) > 0:
        wr = subset["win"].mean()
        print(f"  {cond}: {len(subset):4d} Signale | WR: {wr:.1%}")

print()
print("Win-Rate Score >= 2 mit verschiedenen Bedingungen:")
combos = [
    ("z + bb",        df_r["cond_z"] & df_r["cond_bb"]),
    ("z + sma",       df_r["cond_z"] & df_r["cond_sma"]),
    ("z + rsi",       df_r["cond_z"] & df_r["cond_rsi"]),
    ("bb + sma",      df_r["cond_bb"] & df_r["cond_sma"]),
    ("bb + rsi",      df_r["cond_bb"] & df_r["cond_rsi"]),
    ("z + bb + sma",  df_r["cond_z"] & df_r["cond_bb"] & df_r["cond_sma"]),
    ("z + bb + rsi",  df_r["cond_z"] & df_r["cond_bb"] & df_r["cond_rsi"]),
    ("alle 4",        df_r["cond_z"] & df_r["cond_bb"] & df_r["cond_sma"] & df_r["cond_rsi"]),
]

for name, mask in combos:
    subset = df_r[mask]
    if len(subset) > 0:
        wr = subset["win"].mean()
        print(f"  {name:<20}: {len(subset):4d} Signale | WR: {wr:.1%}")