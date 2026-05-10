import sys
sys.path.insert(0, '.')

API_KEY    = "PKHEK5D2473RJOIDP2IY4LJTLQ"
API_SECRET = "54JNRnw3kw2k8p1K7qMBjzxajoN72ZBGVWVGBgtX9jbo"

from live.alpaca_connector import create_alpaca
from data.fetcher import add_basic_indicators
from strategies.murphy_strategy import add_murphy_indicators

print("=== Alpaca Connector Test ===")
alpaca = create_alpaca(api_key=API_KEY, api_secret=API_SECRET, paper=True)
alpaca.connect()

print()
print("Account:")
acct = alpaca.account_info()
print(f"  Portfolio: ${acct.equity:,.2f}")
print(f"  Cash:      ${acct.balance:,.2f}")

print()
print("QQQ Daten laden (letzte 500 Bars Daily)...")
df = alpaca.get_ohlcv("NAS100", "D1", bars=500)
df = add_basic_indicators(df)
df = add_murphy_indicators(df)
print(f"  {len(df)} Bars  {df.index[0].date()} bis {df.index[-1].date()}")
print(f"  Letzter Close: ${df['Close'].iloc[-1]:.2f}")
print(f"  RSI14: {df['rsi14'].iloc[-1]:.1f}")
print(f"  SMA200: {df['sma200'].iloc[-1]:.2f}")

print()
print("Offene Positionen:")
positions = alpaca.get_open_positions()
if positions:
    for p in positions:
        print(f"  {p.symbol} {p.type} {p.volume} @ {p.open_price:.2f}  PnL: ${p.profit:.2f}")
else:
    print("  Keine offenen Positionen")

print()
print("Alles OK -- Alpaca Paper Trading bereit!")