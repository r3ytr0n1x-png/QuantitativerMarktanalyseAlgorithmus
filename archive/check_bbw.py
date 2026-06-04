import sys
import pandas as pd
sys.path.insert(0, '.')
from data.fetcher import add_basic_indicators
from strategies.mean_reversion import add_mr_indicators

df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")
df = add_basic_indicators(df)
df = add_mr_indicators(df)

print("BBW Statistik:")
print(f"  Mittel: {df['bbw'].mean():.4f}")
print(f"  Min:    {df['bbw'].min():.4f}")
print(f"  Max:    {df['bbw'].max():.4f}")
print()
print("Wie viele Bars unter BBW-Schwelle:")
for threshold in [0.05, 0.07, 0.10, 0.15, 0.20, 0.30]:
    count = (df["bbw"] < threshold).sum()
    pct   = count / len(df) * 100
    print(f"  BBW < {threshold:.2f}: {count:6d} Bars ({pct:.1f}%)")