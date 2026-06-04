# Algorithmic Trading System — FTMO Challenge Bot

**Python · Quantitative Finance · Systematic Trading**

A production-grade algorithmic trading system built for prop firm (FTMO) funded account challenges. Implements systematic strategy research, walk-forward validation to prevent overfitting, and automated live execution with strict risk management.

> **Status:** Paper trading live on Alpaca Markets since May 2026

---

## What This Project Demonstrates

| Skill | Implementation |
|---|---|
| Quantitative Research | Walk-Forward validation, Monte Carlo simulation, regime analysis |
| Software Architecture | Clean modular design, state machines, no global state |
| Risk Engineering | FTMO Guard, equity-based sizing, dynamic ATR stops |
| Data Engineering | Parquet pipeline, multi-source ingestion, vectorized indicators |
| MLOps / Automation | GitHub Actions CI/CD, live execution, Telegram alerts |

---

## System Architecture

```
┌──────────────┐   ┌─────────────────┐   ┌──────────────────┐   ┌─────────────┐
│  Data Layer  │──▶│  Strategy Core  │──▶│  Risk Controller │──▶│  Broker API │
│              │   │                 │   │                  │   │             │
│ • Parquet    │   │ • TTM Breakout  │   │ • FTMO Guard     │   │ • Alpaca    │
│ • TV Export  │   │ • Murphy Trend  │   │ • Equity Sizing  │   │ • Paper     │
│ • Indicators │   │ • News Filter   │   │ • Daily DD Cap   │   │ • Live      │
└──────────────┘   └─────────────────┘   └──────────────────┘   └─────────────┘
```

**Core Engineering Decisions:**

- **Next-Bar Execution** — Signal on bar `i` fires at open of bar `i+1`. Eliminates lookahead bias entirely.
- **Equity-Based Sizing** — Position size calculated on floating equity, not static balance. Prevents over-leverage during drawdowns.
- **FTMO Hard Guard** — Bot self-terminates at -4.5% daily drawdown (before FTMO's -5% limit). Institutional-grade circuit breaker.
- **Max 3 Free Parameters** — Enforced by design. Keeps Walk-Forward search space at ≤18 combinations, making overfitting mathematically difficult.

---

## Strategies

### 1. TTM Breakout (Primary — 15min)
*Inspired by John Carter's TTM Squeeze (Mastering the Trade)*

Identifies periods where Bollinger Bands compress inside Keltner Channels — the market is coiling energy. When the squeeze releases, price breaks the compression zone high or low with momentum confirmation.

```
State Machine:
  [Squeeze ON]  → accumulate bars, record zone High/Low
  [Squeeze OFF] → open 8-bar execution window
  [In Window]   → price breaks zone + momentum + 4H EMA filter
  [Entry]       → SL = 2.2×ATR, TP = 4.4×ATR (RR 1:2)
  [Engine]      → manages exit, resets strategy state
```

**Walk-Forward Results (SP500 15min):**
```
WFE:        0.923   (threshold: 0.6)
OOS Return: +12.15%
OOS MaxDD:  -7.49%
OOS Trades: 134
Verdict:    🟡 BORDERLINE
```

### 2. Murphy Trend (Secondary — Daily)
*Based on John Murphy's Intermarket Analysis*

Trend-following on GLD (Gold ETF) using RSI recovery signals, Stochastic crossovers, and dual SMA trend filter. Trades only in the direction of the primary trend.

**Walk-Forward Results (GLD Daily):**
```
WFE:        3.206   (threshold: 0.6)
OOS Return: +3.00%
OOS MaxDD:  -0.95%
OOS Trades: 19
Verdict:    ✅ BORDERLINE
```

### 3. News Filter (Risk Layer)
Three-layer sentiment filter applied before every trade:

```python
# Layer 1: Economic Calendar (Forex Factory XML)
# Blocks 15min window around: NFP, CPI, FOMC, GDP

# Layer 2: Fear & Greed Index (CNN)
# Extreme Greed (>82) → block longs
# Scales position size: 0.5x to 1.5x

# Layer 3: Trump Social Media RSS
# Monitors Truth Social for market-moving posts
# Reduces size during extreme sentiment
```

---

## Backtesting Engine

Custom-built from scratch. No QuantConnect, no Backtrader — full control over execution logic.

```python
# Next-Bar Execution — the correct way
for i in range(len(df)):
    # 1. Check SL/TP on current bar
    if open_trade:
        check_exit(open_trade, high, low)

    # 2. Execute pending signal at today's open (not yesterday's close)
    if pending_signal:
        execute_at_open(pending_signal, open_price + friction)

    # 3. Generate signal on closed bar
    pending_signal = strategy.generate_signal(df, i)
```

**Realistic friction on every trade:**
```
Spread:    0.5 pips
Slippage:  1.0 pips
Total:     1.5 pips per entry
```

---

## Walk-Forward Validation

Prevents overfitting by validating parameters on unseen data across multiple time periods.

```
Period:  2021 ──────────────────────────────────────── 2026

Window 1: [── IS (9mo) ──────────][OOS (3mo)]
Window 2:          [── IS (9mo) ──────────][OOS (3mo)]
Window 3:                   [── IS (9mo) ──────────][OOS]

WFE = Σ(OOS Returns) / IS Return
WFE > 0.6  ✅ Robust — trade live
WFE > 0.3  🟡 Borderline — reduce size
WFE < 0.3  ❌ Curve-fitted — do not trade
```

---

## Monte Carlo Simulation

1,000 simulations with randomized trade sequence to stress-test worst-case scenarios.

```
SP500 TTM Squeeze — Monte Carlo (1,000 runs):
  Mean Return:    +36.74%
  P5 Return:      +36.74%   ← worst 5% of scenarios
  Mean MaxDD:     -7.58%
  P95 MaxDD:      -4.87%    ← FTMO limit: -10% ✅
  % Profitable:   100%
```

---

## Live Execution

Automated via GitHub Actions — runs every 15 minutes during US market hours.

```yaml
schedule:
  - cron: '*/15 14-21 * * 1-5'
```

**Candle synchronization** — bot calculates exact seconds to next 15min close and sleeps, ensuring signals always based on completed candles:

```python
def wait_for_candle_close(interval_minutes=15):
    minutes     = datetime.now().minute
    next_close  = ((minutes // interval_minutes) + 1) * interval_minutes
    wait        = (next_close - minutes - 1) * 60 + (60 - seconds) + 5
    time.sleep(wait)
```

---

## Project Structure

```
├── ftmo_bot2/                  # Clean production system (v2)
│   ├── data/loader.py          # Parquet data loader
│   ├── indicators/core.py      # Vectorized: ATR, SMA, TTM Squeeze, HTF EMA
│   ├── strategies/
│   │   ├── base.py             # BaseStrategy interface
│   │   └── ttm_engulfing.py    # TTM Breakout (state machine)
│   ├── backtesting/
│   │   ├── engine.py           # Custom backtesting engine
│   │   └── walk_forward.py     # Rolling & anchored WF validation
│   └── run.py                  # CLI entry point
│
├── ftmo_bot1/                  # Research & strategy development (v1)
│   ├── strategies/             # Murphy, TTM, News Filter, Architect-inspired
│   ├── backtesting/            # Advanced analysis, Monte Carlo
│   └── run_alpaca.py           # Live paper trading bot
│
└── README.md
```

---

## Setup & Usage

```bash
git clone https://github.com/YOUR_USERNAME/ftmo-algo-bot
cd ftmo-algo-bot
pip install -r requirements.txt
```

**Data:** Export 15min OHLCV from TradingView (CSV), place in `ftmo_bot2/data/cache/`

```bash
# Run full backtest
cd ftmo_bot2
python run.py

# Run with Walk-Forward validation
python run.py --wf

# Single symbol
python run.py --symbol XAUUSD --wf
```

**Live trading** (paper):
```bash
# Set env vars
export ALPACA_KEY=your_key
export ALPACA_SECRET=your_secret

python run_alpaca.py      # SP500 TTM Squeeze 15min
python run_gld_daily.py   # GLD Murphy Daily
```

---

## Tech Stack

```
Python 3.12     Core language
Pandas/NumPy    Vectorized data processing
Alpaca API      Live paper trading execution
GitHub Actions  Automated scheduling (CI/CD)
Parquet         Efficient time-series storage
TradingView     Historical data source
```

---

## Key Results Summary

| Strategy | Symbol | WFE | OOS Return | MaxDD | Trades/Year |
|---|---|---|---|---|---|
| Murphy Trend | GLD Daily | **3.21** | +3.0% | -0.95% | ~6 |
| TTM Squeeze | SP500 15m | **0.92** | +12.2% | -7.49% | ~27 |
| TTM Breakout | XAUUSD 15m | TBD | TBD | TBD | TBD |

*Walk-Forward tested on 5 years of 15-minute data (25,000+ bars)*

---

## Disclaimer

Educational and research project. Past backtest performance does not guarantee future results. All live trading uses paper (simulated) accounts only.
