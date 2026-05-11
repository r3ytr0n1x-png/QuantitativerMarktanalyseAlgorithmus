import sys
import pandas as pd
import yfinance as yf
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators
from strategies.mean_reversion import add_mr_indicators
from regime_strategy import load_vix, add_regime

df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
df = add_mr_indicators(df)

print("VIX laden...")
vix = load_vix(start="2021-01-01")
print(f"VIX: {len(vix)} Bars  {vix.index[0].date()} bis {vix.index[-1].date()}")

df = add_regime(df, vix)

print(f"\nDataFrame Index: {df.index[0]} bis {df.index[-1]}")
print(f"Regime Spalte vorhanden: {'regime' in df.columns}")
print(f"Regime Werte: {df['regime'].value_counts().to_dict()}")
print(f"Range Bars (regime==2): {(df['regime'] == 2).sum()}")
print()

# Prüfe zscore und rsi2
print("Indikatoren Check:")
print(f"  zscore_20 NaN: {df['zscore_20'].isna().sum()}")
print(f"  rsi2 NaN:      {df['rsi2'].isna().sum()}")
print(f"  bbw NaN:       {df['bbw'].isna().sum()}")
print()

# Manuell Signal prüfen bei Range-Bars
range_df = df[df["regime"] == 2].dropna()
print(f"Range Bars ohne NaN: {len(range_df)}")
print(f"zscore_20 < -1.0: {(range_df['zscore_20'] < -1.0).sum()}")
print(f"rsi2 < 30:        {(range_df['rsi2'] < 30).sum()}")
print(f"Close < bb_lower: {(range_df['Close'] < range_df['bb_lower']).sum()}")

# Wie oft 2+ Bedingungen gleichzeitig?
cond = (
    (range_df['zscore_20'] < -1.0).astype(int) +
    (range_df['rsi2'] < 30).astype(int) +
    (range_df['Close'] < range_df['bb_lower']).astype(int) +
    (range_df['Close'] > range_df['sma200']).astype(int)
)
print(f"\nScore Verteilung im Range-Regime:")
print(cond.value_counts().sort_index().to_dict())
print(f"Score >= 2: {(cond >= 2).sum()} Bars")
print(f"Score >= 3: {(cond >= 3).sum()} Bars")