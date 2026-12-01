# SPY Trading Lab

A Windows desktop app (Python + Tkinter) for researching trading signals on **SPY**, the ETF that follows the S&P 500.
Research only. Not financial advice.

## What it does

**Price data**: SPY from Yahoo Finance, regular market hours, saved to a local archive that grows with every refresh:
5-minute bars (last 60 days), hourly bars (2 years) and daily bars (since 1993). The data is cleaned
(unfinished bars, impossible prices and one-bar spikes are removed) and refreshed every 5 minutes.

**Tab 1: AI models (evolution)**
- Predicts up or down, up/down/sideways, or big move vs quiet, for a time ahead you choose:
  3 market hours, 12 clock hours (the next opening price), the next market day, or 3 market days.
- Each generation trains many models (simple formula, decision trees, neural network); the best are kept and varied.
- You choose the inputs (price change, volatility, volume, time and calendar, news releases), the goal
  (steady profit, most profit, most correct guesses), how different new models are from the best ones,
  which kinds of model are allowed, and the neural network size.
- **Until X% profit**: fresh runs until one reaches your profit in the final test, then an honest check
  on the newest 10% of the bars, which no run ever saw.
- **Walk-forward test**: one fresh run per month (hourly) or week (5-minute), each learning only on the bars
  before the period it trades, with a pass/fail checklist against holding SPY.

**Tab 2: Simple rule (buy the dip)**: the RSI(2) method
- Buy when the price is above its 200-bar average and the 2-bar RSI is very low; sell above a short average
  or after a maximum number of bars. Signals at the close, trades at the next bar's open.
- Learn / choose / final test split, compared with buy and hold.
- **Alerts** (sound + pop-up) on new BUY / SELL signals of the watched rule. Orders are placed by hand
  (the app does not connect to a broker).
- **Paper trading log**: what the watched rule would have done since it was chosen, on new prices only.

## Files

| File | What it is |
|---|---|
| `spy_trading_lab.py` | The app |
| `SPY Trading Lab.bat` | Double-click to start it (edit the Python path inside for your computer) |
| `spy_rsi2_bot.py` | Stand-alone RSI(2) SPY backtest script |
| `paper_log.py`, `trading_starter.ipynb` | Early experiments |
| `gold_*.py`, `old_versions/` | Earlier gold experiments and the old gold apps |

Downloaded prices, results, saved models and personal settings are created in `spy_trading_lab/`
and are not part of the repository.

## Run it

```
pip install -r requirements.txt
python spy_trading_lab.py
```
