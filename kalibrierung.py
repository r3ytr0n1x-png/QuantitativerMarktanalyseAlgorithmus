import sys
sys.path.insert(0, '.')
import pandas as pd

df = pd.read_parquet("data/cache/NAS100_15m_full.parquet")

# Ein realer Trade: 1 QQQ Aktie, $5 Bewegung
price     = 500.0   # QQQ Preis 2022
move      = 5.0     # $5 Bewegung
qty       = 10      # 10 Aktien

real_pnl  = move * qty
print(f"Realer PnL: ${real_pnl}")

# Was unser Bot berechnet:
lots      = 0.1
pip_value = 100.0
bot_pnl   = move * lots * pip_value
print(f"Bot PnL:    ${bot_pnl}")

# Korrekte pip_value fuer QQQ:
# 1 Lot = 100 Aktien (Standard)
# pip_value sollte = 1.0 sein (1 Dollar Bewegung = $1 pro Aktie)
print()
print("ATR Analyse:")
from data.fetcher import add_basic_indicators
df = add_basic_indicators(df)
print(f"ATR14 Mittel: ${df['ATR14'].mean():.2f}")
print(f"ATR14 Min:    ${df['ATR14'].min():.2f}")
print(f"ATR14 Max:    ${df['ATR14'].max():.2f}")
print(f"Close Mittel: ${df['Close'].mean():.2f}")
print(f"ATR/Close %:  {df['ATR14'].mean()/df['Close'].mean()*100:.3f}%")