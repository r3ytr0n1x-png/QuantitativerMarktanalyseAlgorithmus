"""
Base Strategy
==============
Minimal base class for all trading strategies.

Rules:
- generate_signal() returns "buy", "sell", or "flat"
- _sl and _tp must be set BEFORE returning "buy" or "sell"
- No engine-specific attributes (_tp1, _tp2 etc.)
- reset() is called by the engine after every trade
"""

from __future__ import annotations
import pandas as pd


class BaseStrategy:

    def __init__(self):
        self._position = 0      # 1=long, -1=short, 0=flat
        self._sl       = 0.0   # Stop loss price
        self._tp       = 0.0   # Take profit price

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        """
        Generate signal for bar i (must be a closed bar).
        Returns: "buy", "sell", or "flat"

        Important: set self._sl and self._tp before returning "buy"/"sell"
        """
        raise NotImplementedError

    def reset(self) -> None:
        """
        Called by the engine after every trade closes.
        Override in subclass to reset strategy-specific state.
        """
        self._position = 0
        self._sl       = 0.0
        self._tp       = 0.0
