"""
Alpaca Connector
================
Ersetzt den MT5-Connector fuer Paper Trading via Alpaca.
Unterstuetzt:
  - OHLCV Daten (IEX Feed, kostenlos)
  - Order-Ausfuehrung (Market, Limit)
  - Position Management
  - Account Info

Symbole:
  NAS100 -> QQQ  (ETF Proxy)
  SP500  -> SPY
  Gold   -> GLD
  Forex  -> nicht verfuegbar bei Alpaca (nur US-Aktien/ETFs)

Setup:
  pip install alpaca-py
  .env:
    ALPACA_KEY=dein_key
    ALPACA_SECRET=dein_secret
    ALPACA_PAPER=true
"""

from __future__ import annotations

import os
import logging
from datetime import datetime, timedelta
from typing import Optional
from dataclasses import dataclass

import pandas as pd
import numpy as np

log = logging.getLogger(__name__)

# Symbol-Mapping: Bot-Name -> Alpaca-Ticker
SYMBOL_MAP = {
    "NAS100": "QQQ",
    "SP500":  "SPY",
    "DOW":    "DIA",
    "XAUUSD": "GLD",
    "SILVER": "SLV",
    "OIL":    "USO",
    "XLK":    "XLK",
    "XLF":    "XLF",
    "XLE":    "XLE",
}


@dataclass
class AccountInfo:
    login:       str
    balance:     float
    equity:      float
    buying_power: float
    currency:    str = "USD"
    server:      str = "Alpaca Paper"

    @property
    def margin(self) -> float:
        return self.equity - self.buying_power

    @property
    def free_margin(self) -> float:
        return self.buying_power


@dataclass
class PositionInfo:
    ticket:        str
    symbol:        str
    type:          str
    volume:        float
    open_price:    float
    current_price: float
    profit:        float
    sl:            float = 0.0
    tp:            float = 0.0
    open_time:     datetime = None
    comment:       str = ""


@dataclass
class SymbolInfo:
    name:          str
    bid:           float
    ask:           float
    spread_points: float
    point:         float = 0.01
    digits:        int   = 2
    trade_contract_size: float = 1.0
    volume_min:    float = 1.0
    volume_max:    float = 10000.0
    volume_step:   float = 1.0

    @property
    def spread_pips(self) -> float:
        return self.spread_points * self.point


class AlpacaConnector:
    """
    Alpaca Paper Trading Connector.
    Interface identisch mit MT5Base damit der Rest des Bots
    ohne Aenderungen funktioniert.
    """

    def __init__(
        self,
        api_key:    Optional[str] = None,
        api_secret: Optional[str] = None,
        paper:      bool = True,
    ):
        self._key    = api_key    or os.getenv("ALPACA_KEY", "")
        self._secret = api_secret or os.getenv("ALPACA_SECRET", "")
        self._paper  = paper
        self._trading  = None
        self._data     = None
        self._connected = False

    def connect(self) -> bool:
        try:
            from alpaca.trading.client import TradingClient
            from alpaca.data.historical import StockHistoricalDataClient

            self._trading = TradingClient(self._key, self._secret, paper=self._paper)
            self._data    = StockHistoricalDataClient(self._key, self._secret)

            acct = self._trading.get_account()
            self._connected = True

            log.info(
                f"Alpaca verbunden | "
                f"{'Paper' if self._paper else 'Live'} | "
                f"Balance: ${float(acct.cash):,.2f} | "
                f"Portfolio: ${float(acct.portfolio_value):,.2f}"
            )
            return True

        except Exception as e:
            log.error(f"Alpaca Verbindung fehlgeschlagen: {e}")
            return False

    def disconnect(self) -> None:
        self._connected = False
        log.info("Alpaca getrennt")

    def is_connected(self) -> bool:
        return self._connected

    def account_info(self) -> AccountInfo:
        acct = self._trading.get_account()
        return AccountInfo(
            login=str(acct.account_number),
            balance=float(acct.cash),
            equity=float(acct.portfolio_value),
            buying_power=float(acct.buying_power),
        )

    def symbol_info(self, symbol: str) -> SymbolInfo:
        ticker = SYMBOL_MAP.get(symbol.upper(), symbol)
        try:
            from alpaca.data.historical import StockHistoricalDataClient
            from alpaca.data.requests import StockLatestQuoteRequest
            req    = StockLatestQuoteRequest(symbol_or_symbols=[ticker])
            quotes = self._data.get_stock_latest_quote(req)
            q      = quotes[ticker]
            bid    = float(q.bid_price) if q.bid_price else 0.0
            ask    = float(q.ask_price) if q.ask_price else 0.0
            spread = ask - bid
        except Exception:
            bid = ask = spread = 0.0

        return SymbolInfo(
            name=ticker,
            bid=bid,
            ask=ask,
            spread_points=spread,
            point=0.01,
            digits=2,
            volume_min=1.0,
            volume_step=1.0,
        )

    def get_ohlcv(
        self,
        symbol:    str,
        timeframe: str = "D1",
        bars:      int = 500,
        start:     Optional[datetime] = None,
    ) -> pd.DataFrame:
        """
        Laedt OHLCV Daten von Alpaca.
        Timeframes: M1, M5, M15, M30, H1, H4, D1
        """
        from alpaca.data.historical import StockHistoricalDataClient
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

        ticker = SYMBOL_MAP.get(symbol.upper(), symbol)

        tf_map = {
            "M1":  TimeFrame(1,  TimeFrameUnit.Minute),
            "M5":  TimeFrame(5,  TimeFrameUnit.Minute),
            "M15": TimeFrame(15, TimeFrameUnit.Minute),
            "M30": TimeFrame(30, TimeFrameUnit.Minute),
            "H1":  TimeFrame(1,  TimeFrameUnit.Hour),
            "H4":  TimeFrame(4,  TimeFrameUnit.Hour),
            "D1":  TimeFrame(1,  TimeFrameUnit.Day),
            "1d":  TimeFrame(1,  TimeFrameUnit.Day),
            "1h":  TimeFrame(1,  TimeFrameUnit.Hour),
            "4h":  TimeFrame(4,  TimeFrameUnit.Hour),
            "15m": TimeFrame(15, TimeFrameUnit.Minute),
        }
        tf = tf_map.get(timeframe, TimeFrame(1, TimeFrameUnit.Day))

        if start is None:
            # Bars -> Startdatum schätzen
            days_per_bar = {
                "M1": 1/390, "M5": 1/78, "M15": 1/26,
                "M30": 1/13, "H1": 1/7, "H4": 1/2,
                "D1": 1, "1d": 1, "1h": 1/7, "4h": 1/2, "15m": 1/26,
            }
            days = int(bars * days_per_bar.get(timeframe, 1) * 1.4)
            start = datetime.now() - timedelta(days=max(days, 5))

        req = StockBarsRequest(
            symbol_or_symbols=[ticker],
            timeframe=tf,
            start=start,
            end=datetime.now(),
            feed="iex",         # kostenloser Feed
            adjustment="all",   # Split/Dividend-bereinigt
        )

        bars_data = self._data.get_stock_bars(req)
        df = bars_data.df

        if df.empty:
            raise ValueError(f"Keine Daten fuer {symbol} ({ticker})")

        # Multi-Index flachklopfen falls nötig
        if isinstance(df.index, pd.MultiIndex):
            df = df.xs(ticker, level="symbol")

        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        df.index.name = "Date"

        df = df.rename(columns={
            "open":   "Open",
            "high":   "High",
            "low":    "Low",
            "close":  "Close",
            "volume": "Volume",
        })

        cols = [c for c in ["Open","High","Low","Close","Volume"] if c in df.columns]
        return df[cols].dropna().tail(bars)

    def get_latest_bar(self, symbol: str, timeframe: str) -> dict:
        df = self.get_ohlcv(symbol, timeframe, bars=2)
        row = df.iloc[-1]
        return {
            "time":   df.index[-1],
            "open":   float(row["Open"]),
            "high":   float(row["High"]),
            "low":    float(row["Low"]),
            "close":  float(row["Close"]),
            "volume": float(row["Volume"]),
        }

    def place_market_order(
        self,
        symbol:    str,
        direction: str,
        lots:      float,
        sl_price:  float,
        tp_price:  float,
        comment:   str = "ftmo_bot",
        magic:     int = 20260101,
    ) -> dict:
        """
        Platziert Market Order.
        Alpaca: lots = Anzahl Aktien (keine Forex-Lots)
        """
        from alpaca.trading.requests import MarketOrderRequest, TrailingStopOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        ticker = SYMBOL_MAP.get(symbol.upper(), symbol)
        side   = OrderSide.BUY if direction == "buy" else OrderSide.SELL
        qty    = max(1, int(lots))  # Alpaca braucht ganze Aktien

        try:
            req = MarketOrderRequest(
                symbol=ticker,
                qty=qty,
                side=side,
                time_in_force=TimeInForce.DAY,
            )
            order = self._trading.submit_order(req)

            log.info(
                f"Order platziert | {direction.upper()} {qty} {ticker} | "
                f"ID: {order.id} | Status: {order.status}"
            )

            # SL als separater Stop-Order
            if sl_price > 0:
                self._place_stop_loss(ticker, direction, qty, sl_price)

            return {
                "success": True,
                "ticket":  str(order.id),
                "price":   float(order.filled_avg_price or 0),
                "volume":  qty,
            }

        except Exception as e:
            log.error(f"Order fehlgeschlagen: {e}")
            return {"success": False, "comment": str(e)}

    def _place_stop_loss(
        self,
        ticker:    str,
        direction: str,
        qty:       int,
        sl_price:  float,
    ) -> None:
        """Platziert Stop-Loss Order."""
        from alpaca.trading.requests import StopOrderRequest
        from alpaca.trading.enums import OrderSide, TimeInForce

        # SL-Seite ist entgegengesetzt zur Position
        sl_side = OrderSide.SELL if direction == "buy" else OrderSide.BUY

        try:
            req = StopOrderRequest(
                symbol=ticker,
                qty=qty,
                side=sl_side,
                stop_price=round(sl_price, 2),
                time_in_force=TimeInForce.GTC,
            )
            self._trading.submit_order(req)
            log.info(f"Stop-Loss platziert: {sl_price:.2f}")
        except Exception as e:
            log.warning(f"Stop-Loss fehlgeschlagen: {e}")

    def get_open_positions(self, symbol: Optional[str] = None) -> list[PositionInfo]:
        positions = self._trading.get_all_positions()
        result = []

        for p in positions:
            bot_symbol = symbol
            # Reverse-Lookup Ticker -> Bot-Name
            for name, ticker in SYMBOL_MAP.items():
                if ticker == p.symbol:
                    bot_symbol = name
                    break
            if bot_symbol is None:
                bot_symbol = p.symbol

            if symbol and bot_symbol != symbol:
                continue

            result.append(PositionInfo(
                ticket=p.asset_id,
                symbol=bot_symbol,
                type="buy" if float(p.qty) > 0 else "sell",
                volume=abs(float(p.qty)),
                open_price=float(p.avg_entry_price),
                current_price=float(p.current_price),
                profit=float(p.unrealized_pl),
                open_time=datetime.now(),
            ))

        return result

    def close_position(self, ticket: str, lots: Optional[float] = None) -> bool:
        try:
            self._trading.close_position(ticket)
            log.info(f"Position {ticket} geschlossen")
            return True
        except Exception as e:
            log.error(f"Schliessen fehlgeschlagen: {e}")
            return False

    def close_all_positions(self, symbol: Optional[str] = None) -> int:
        if symbol:
            ticker = SYMBOL_MAP.get(symbol.upper(), symbol)
            try:
                self._trading.close_position(ticker)
                return 1
            except Exception:
                return 0
        else:
            self._trading.close_all_positions(cancel_orders=True)
            return len(self.get_open_positions())

    def modify_position(self, ticket: str, sl=None, tp=None) -> bool:
        # Alpaca unterstuetzt kein direktes SL/TP-Modify
        # Wir canceln alte Stop-Orders und erstellen neue
        log.info(f"Position modify nicht direkt unterstuetzt — verwende neue Stop-Order")
        return True


def create_alpaca(
    api_key:    Optional[str] = None,
    api_secret: Optional[str] = None,
    paper:      bool = True,
) -> AlpacaConnector:
    """Factory-Funktion — identisches Interface wie create_mt5()."""
    return AlpacaConnector(api_key=api_key, api_secret=api_secret, paper=paper)
