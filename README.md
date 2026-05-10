# FTMO Algo-Bot — Vollständige Dokumentation

## Projektstruktur

```
ftmo_bot/
├── backtest.py          ← Kern: Strategy + Backtesting Engine
├── mt5_connector.py     ← Live-Trading via MetaTrader 5
├── README.md            ← Diese Datei
└── requirements.txt     ← Python-Abhängigkeiten
```

---

## Strategie-Übersicht

### Kern-Logik: SMC Breakout-Retest + Almanac Filter

```
HTF (H4/Daily) → Trend-Bias (EMA200)
       ↓
MTF (H1)       → Order Block erkennen (BullishOB / BearishOB)
       ↓
Almanac Filter → Saisonalen Score prüfen (Best Six Months, Pres. Cycle)
       ↓
LTF (M15)      → Einstieg auf Retest (noch nicht implementiert → nächster Schritt)
       ↓
Risk Manager   → Position Size (1% Risiko), SL/TP (1:3 RR)
       ↓
FTMO Guard     → Tages-/Gesamtlimit prüfen vor jeder Order
```

---

## Almanac-Strategien (aus dem Buch implementiert)

| Strategie | Beschreibung | Implementiert |
|---|---|---|
| Best Six Months | Nov–Apr bullish, Mai–Okt bearish | ✓ |
| January Barometer | Januar-Performance = Jahres-Bias | ✓ |
| Presidential Cycle | 2026 = Midterm = Q2-Q3 schwach, Q4 bullish | ✓ |
| Santa Claus Rally | 26. Dez – 2. Jan bullish | ✓ |
| Monthly Bias | Historische Monats-Performance | ✓ |
| Options Expiration | 3. Freitag im Monat (Sept/Okt bearish) | ✓ |

---

## FTMO-Regelwerk (implementiert)

| Regel | FTMO-Limit | Bot-Einstellung | Status |
|---|---|---|---|
| Tagesverlust | -5% | Hard-Stop bei -4% | ✓ |
| Gesamtverlust | -10% | Hard-Stop bei -8% | ✓ |
| Profit Target | +10% | Ziel +10% | ✓ |
| Min. Trading-Tage | 4 | Wird gezählt | ✓ |
| Position Sizing | — | 1% Risiko pro Trade | ✓ |
| Risk/Reward | — | Minimum 1:3 | ✓ |

---

## Schnellstart

### Backtest ausführen
```bash
python backtest.py
```

### Live-Bot starten (MT5 erforderlich — Windows)
```python
from mt5_connector import LiveBot

bot = LiveBot(symbol="NAS100", timeframe="H1")
bot.start(
    login=12345678,           # MT5-Kontonummer
    password="dein_passwort",
    server="ICMarkets-Demo"   # Broker-Server
)
```

---

## Nächste Entwicklungsschritte

### Phase 2: Signal-Verfeinerung
- [ ] Multi-Timeframe-Bestätigung (H4 Bias + H1 Entry)
- [ ] Fair Value Gap (FVG) als Entry-Trigger
- [ ] Change of Character (CHoCH) Erkennung
- [ ] Wirtschaftskalender-Integration (keine Orders vor NFP, FOMC)

### Phase 3: Optimierung
- [ ] Walk-Forward-Analyse (Overfitting vermeiden)
- [ ] Parameter-Optimierung (Lookback, ATR-Multiplier)
- [ ] Multi-Symbol-Portfolio-Backtest
- [ ] Monte-Carlo-Simulation für Robustheit

### Phase 4: Live-Deployment
- [ ] Telegram-Alerts bei Trade-Einstieg/-Ausgang
- [ ] Web-Dashboard (Equity-Kurve, offene Positionen)
- [ ] VPS-Deployment (Windows Server für MT5)
- [ ] Automatischer Daily-Report

---

## FTMO Challenge — Checkliste

- [ ] Demo-Konto bei FTMO-kompatiblem Broker erstellen
- [ ] Bot 3-6 Monate auf Demo backtesten / forward testen
- [ ] Win-Rate > 45%, Profit Factor > 1.5 anstreben
- [ ] Nie mehr als 0.5% Tagesverlust in Forward-Tests
- [ ] FTMO Challenge kaufen (ab $155 für $10k Konto)
- [ ] Challenge starten, Bot laufen lassen
