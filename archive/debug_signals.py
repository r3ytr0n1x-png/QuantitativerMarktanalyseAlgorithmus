import sys
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
import pandas as pd
import numpy as np

df = yf.download("QQQ", start="2010-01-01", progress=False, multi_level_index=False)
df.columns = [c.capitalize() for c in df.columns]
df.index.name = "Date"
df = df[["Open","High","Low","Close","Volume"]].dropna()
df = add_basic_indicators(df)
df = add_murphy_indicators(df)

# Zeige warum 2017 und 2023 keine Trades haben
for year in [2017, 2022, 2023]:
    slice_df = df[(df.index >= f"{year}-01-01") & (df.index <= f"{year}-12-31")]
    print(f"\n=== {year}: {len(slice_df)} Bars ===")

    # Zähle wie oft jede Bedingung erfüllt ist
    trend_up_count    = 0
    rsi_cross_count   = 0
    stoch_bull_count  = 0
    both_count        = 0

    for i in range(1, len(slice_df)):
        row   = slice_df.iloc[i]
        prev  = slice_df.iloc[i-1]

        if any(pd.isna(row.get(c, float("nan")))
               for c in ["rsi14","stoch_k","stoch_d","sma50","sma200","momentum10"]):
            continue

        close  = float(row["Close"])
        sma50  = float(row["sma50"])
        sma200 = float(row["sma200"])
        rsi    = float(row["rsi14"])
        rsi_p  = float(prev["rsi14"])
        stk    = float(row["stoch_k"])
        std_   = float(row["stoch_d"])
        stk_p  = float(prev["stoch_k"])
        std_p  = float(prev["stoch_d"])

        trend_up     = close > sma50 > sma200
        rsi_cross    = rsi_p < 50 and rsi >= 50
        stoch_bull   = (stk > std_) and (stk_p <= std_p) and stk < 60

        if trend_up:
            trend_up_count += 1
        if rsi_cross:
            rsi_cross_count += 1
        if stoch_bull:
            stoch_bull_count += 1
        if trend_up and (rsi_cross or stoch_bull):
            both_count += 1

    print(f"  Trend up (Bars):    {trend_up_count}/{len(slice_df)}")
    print(f"  RSI 50 Cross:       {rsi_cross_count}")
    print(f"  Stoch Bull Cross:   {stoch_bull_count}")
    print(f"  Trend + Signal:     {both_count}  <-- das sind potenzielle Entries")
    print(f"  Avg Close:          {slice_df['Close'].mean():.0f}")
    print(f"  SMA200 start:       {slice_df['sma200'].iloc[0]:.0f}")
    print(f"  SMA200 end:         {slice_df['sma200'].iloc[-1]:.0f}")