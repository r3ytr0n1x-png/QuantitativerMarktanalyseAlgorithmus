# FTMO Algorithmic Trading Bot

> A production-grade algorithmic trading system designed for prop firm (FTMO) challenges. Built in Python with a clean, modular architecture — no black-box indicators, no overfitting.

---

## Overview

This project implements a fully automated trading bot targeting the FTMO Challenge (+5% in 30 days, max -10% drawdown). The system is built around three validated strategies, a custom backtesting engine with Walk-Forward validation, and a real-time risk management layer.

**Live Paper Trading:** Running on Alpaca Markets (paper account) with automated execution via GitHub Actions every 15 minutes.

---

## Architecture

```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐    ┌──────────────┐
│   Data Engine   │───▶│  Strategy Core   │───▶│ Risk Controller │───▶│  Broker API  │
│                 │    │                  │    │                 │    │              │
│ • Parquet Cache │    │ • TTM Breakout   │    │ • FTMO Guard    │    │ • Alpaca     │
│ • TV Import     │    │ • Murphy Trend   │    │ • Equity Sizing │    │ • Paper/Live │
│ • Indicators    │    │ • News Filter    │    │ • Daily DD Cap  │    │              │
└─────────────────┘    └──────────────────┘    └─────────────────┘    └──────────────┘
```

**Key Design Principles:**
- **Next-Bar Execution** — Signal on bar `i`, order fires at open of bar `i+1` (no lookahead bias)
- **Equity-Based Sizing** — Lot size calculated on real-time equity, not static balance
- **Hard FTMO Guard** — Bot shuts down at -4.5% daily drawdown (before FTMO's -5% limit triggers)
- **Max 3 Optimizable Parameters** — Prevents curve-fitting by design

---

## Validated Strategies

| Strategy | Symbol | Timeframe | WFE | OOS Return | OOS MaxDD | Status |
|---|---|---|---|---|---|---|
| Murphy Trend | GLD | Daily | 3.206 | +3.00% | -0.95% | ✅ Live |
| TTM Squeeze | SP500 | 15min | 0.923 | +12.15% | -7.49% | ✅ Live |
| TTM Breakout | XAUUSD | 15min | TBD | TBD | TBD | 🔄 Testing |

**Walk-Forward Efficiency (WFE)** measures how well In-Sample performance translates Out-of-Sample. WFE > 0.6 = robust strategy.

---

## Project Structure

```
ftmo_bot2/
├── data/
│   └── loader.py              # Parquet data loader
├── indicators/
│   └── core.py                # Vectorized indicators (ATR, SMA, TTM Squeeze, HTF EMA)
├── strategies/
│   ├── base.py                # BaseStrategy class
│   └── ttm_engulfing.py       # TTM Breakout Strategy (state machine)
├── backtesting/
│   ├── engine.py              # Clean backtesting engine (next-bar execution)
│   └── walk_forward.py        # Rolling & anchored walk-forward validation
├── risk/
│   └── ftmo_guard.py          # FTMO risk rules enforcement
└── run.py                     # Main entry point
```

---

## Backtesting Engine

Custom-built engine with production-grade features:

- **Next-Bar Execution** — No signal repainting
- **Spread + Slippage Penalty** — Every trade penalized by 1.5 pips
- **Unified Exit State** — Engine calls `strategy.reset()` after every trade (no ghost positions)
- **DataFrame Isolation** — Deep copies prevent data mutation across Walk-Forward windows
- **Asset-Specific Lot Sizing** — Gold and indices sized correctly per contract spec

```python
cfg = EngineConfig(
    initial_balance = 100_000,
    risk_per_trade  = 0.005,    # 0.5% equity per trade
    spread_pips     = 0.5,
    slippage_pips   = 1.0,
    max_daily_dd    = 0.045,    # Hard stop at -4.5%
    max_total_dd    = 0.09,     # Hard stop at -9%
)
```

---

## TTM Breakout Strategy

Based on John Carter's TTM Squeeze (from *Mastering the Trade*). The squeeze identifies periods of low volatility (Bollinger Bands inside Keltner Channels) before an explosive move.

**State Machine Logic:**
```
[Squeeze ON]  → Count compression bars
                Record zone High/Low
      ↓
[Squeeze OFF] → Open 8-bar execution window
      ↓
[In Window]   → Price breaks zone High/Low
                + Momentum confirms
                + 4H EMA macro filter
      ↓
[Entry]       → ATR-based SL/TP (RR 1:2)
```

**Fixed Constants (not optimized):**
```
SL = 2.2 × ATR14
TP = 2.0 × SL     → Break-even at 33% Win Rate
```

**Optimizable Parameters (only 3 → 18 combinations):**
```
min_squeeze_bars : [5, 10, 15]
atr_sl_mult      : [1.8, 2.2, 2.6]
cooldown         : [4, 6]
```

---

## News Filter

Three-layer news filter blocks trades during high-impact events:

```python
# 1. Economic Calendar (Forex Factory)
#    Blocks 15min before/after: NFP, CPI, FOMC, GDP

# 2. Fear & Greed Index (CNN)
#    Extreme Greed (>82) → no long entries
#    Extreme Fear  (<18) → no short entries
#    Scales position size: 0.5x to 1.5x

# 3. Trump Truth Social RSS
#    Monitors for market-moving posts
#    Reduces position size during extreme sentiment
```

---

## Live Trading

The bot runs automatically via **GitHub Actions** every 15 minutes on US market hours (Monday–Friday).

```yaml
# .github/workflows/bot.yml
schedule:
  - cron: '*/15 14-21 * * 1-5'  # Every 15min, 14:00-21:00 UTC
```

**Candle Synchronization:** Bot waits for the exact 15-minute candle close before scanning, ensuring signals are always based on completed bars.

```python
def wait_for_candle_close(interval_minutes=15):
    # Calculates exact seconds until next candle close
    # Adds 5-second buffer for data propagation
```

---

## Walk-Forward Validation

Prevents overfitting by testing strategy robustness across multiple time periods:

```
IS Period (9 months) → Optimize parameters
OOS Period (3 months) → Validate on unseen data
→ Roll forward by 3 months
→ Repeat across full dataset
```

```
WFE = OOS Return / IS Return

WFE > 0.6  → ✅ PASS (robust)
WFE > 0.3  → 🟡 BORDERLINE (reduce position size)
WFE < 0.3  → ❌ FAILED (curve-fitted)
```

---

## Monte Carlo Simulation

1,000 simulations with randomized trade order to stress-test strategies:

```
SP500 TTM Squeeze Results:
  Mean Return:   +36.74%
  P5 Return:     +36.74%   (worst 5% of scenarios)
  P95 MaxDD:     -4.87%    (FTMO safe ✅)
  % Profitable:  100%
```

---

## Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.12 | Core language |
| Pandas / NumPy | Data processing & indicators |
| Alpaca Markets API | Live paper trading |
| GitHub Actions | Automated scheduling |
| Parquet | Efficient data storage |
| TradingView | Historical data export |

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/ftmo-algo-bot
cd ftmo-algo-bot
pip install -r requirements.txt
```

**Configure API keys** in `.env`:
```
ALPACA_KEY=your_key
ALPACA_SECRET=your_secret
TELEGRAM_BOT_TOKEN=optional
TELEGRAM_CHAT_ID=optional
```

**Run backtest:**
```bash
cd ftmo_bot2
python run.py
```

**Run live paper bot:**
```bash
python run_alpaca.py   # SP500 TTM Squeeze 15min
python run_gld_daily.py  # GLD Murphy Daily
```

---

## Results (Paper Trading)

*Paper trading started May 2026. Results updated monthly.*

| Month | Strategy | Trades | PnL | MaxDD |
|---|---|---|---|---|
| May 2026 | SP500 TTM | — | — | — |
| May 2026 | GLD Murphy | — | — | — |

---

## Disclaimer

This project is for educational and research purposes. Past backtest results do not guarantee future performance. Algorithmic trading carries significant financial risk. Never trade with capital you cannot afford to lose.

---

## Author

Built as a personal project to explore systematic trading, quantitative strategy development, and production-grade bot architecture.

*Strategies validated via Walk-Forward testing on 5+ years of 15-minute data.*
