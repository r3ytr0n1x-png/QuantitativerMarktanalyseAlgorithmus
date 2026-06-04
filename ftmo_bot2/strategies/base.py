"""
Base Strategy
==============
Minimale Basisklasse. Keine versteckten Parameter.
SL/TP werden von der Strategie selbst gesetzt.
"""

from __future__ import annotations
import pandas as pd


class BaseStrategy:
    """
    Basisklasse für alle Strategien.

    Regeln:
    - generate_signal() gibt "buy", "sell" oder "flat" zurück
    - SL/TP werden als Attribute gesetzt BEVOR "buy"/"sell" zurückgegeben wird
    - Keine Engine-abhängigen Attribute (_tp1, _tp2 etc.)
    """

    def __init__(self):
        self._position = 0    # 1=long, -1=short, 0=flat
        self._sl       = 0.0  # Stop Loss Preis
        self._tp       = 0.0  # Take Profit Preis

    def generate_signal(self, df: pd.DataFrame, i: int) -> str:
        """
        Gibt Signal für Bar i zurück.
        Bar i muss GESCHLOSSEN sein (Next-Bar Execution).
        """
        raise NotImplementedError

    def reset(self) -> None:
        """Setzt Strategie-State zurück (für WF-Tests)."""
        self._position = 0
        self._sl       = 0.0
        self._tp       = 0.0
