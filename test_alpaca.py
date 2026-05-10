import sys
sys.path.insert(0, '.')

API_KEY    = "PKHEK5D2473RJOIDP2IY4LJTLQ"
API_SECRET = "54JNRnw3kw2k8p1K7qMBjzxajoN72ZBGVWVGBgtX9jbo"
BASE_URL   = "https://paper-api.alpaca.markets"

from alpaca.trading.client import TradingClient
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from datetime import datetime, timedelta

print("Verbinde mit Alpaca Paper Trading...")

try:
    # Trading Client
    trading = TradingClient(API_KEY, API_SECRET, paper=True)
    account = trading.get_account()
    print(f"Account Status:  {account.status}")
    print(f"Buying Power:    ${float(account.buying_power):,.2f}")
    print(f"Portfolio Value: ${float(account.portfolio_value):,.2f}")
    print(f"Cash:            ${float(account.cash):,.2f}")
    print()

    # Daten Client
    data_client = StockHistoricalDataClient(API_KEY, API_SECRET)

    # QQQ Daten laden (NAS100 Proxy)
    request = StockBarsRequest(
        symbol_or_symbols=["QQQ"],
        timeframe=TimeFrame.Day,
        start=datetime.now() - timedelta(days=30),
        end=datetime.now(),
        feed="iex",  # kostenloser Feed
    )
    bars = data_client.get_stock_bars(request)
    df = bars.df
    print(f"QQQ Daten: {len(df)} Bars")
    print(df.tail(3)[["open","high","low","close","volume"]])
    print()
    print("Verbindung OK — Alpaca Paper Trading bereit!")

except Exception as e:
    print(f"Fehler: {e}")
    print()
    print("Checklist:")
    print("  1. API Key und Secret korrekt eingetragen?")
    print("  2. Paper=True gesetzt?")
    print("  3. py -3.12 -m pip install alpaca-py ausgefuehrt?")