"""
SPY mean-reversion trading bot: train, validate and test.

THE IDEA (long only)
  - Only buy when SPY is in an uptrend: close above its 200-day average.
  - Buy a short dip: the 2-day RSI is very low (below entry_rsi).
  - Sell when the price bounces back above a short average (exit_ma days),
    or after max_days days, whichever comes first.

HOW IT AVOIDS CHEATING (look-ahead bias)
  - Every signal is calculated with the day's CLOSE.
  - The trade happens at the NEXT day's OPEN, which we could not know at the close.

HOW THE SETTINGS ARE CHOSEN (train / validate / test)
  1. TRAIN     2010-2017: try all 24 combinations, keep the 5 best by Sharpe ratio.
  2. VALIDATE  2018-2021: re-run those 5, pick the one with the best Sharpe here.
  3. TEST      2022-today: run ONLY the chosen settings, once, and compare with buy-and-hold.
  The test years are never used to choose anything, so the test is an honest check.

RUN IT
    python spy_rsi2_bot.py                 (downloads SPY from Yahoo Finance)
    python spy_rsi2_bot.py my_prices.csv   (uses your own file: Date, Open, High, Low, Close)

Uses only pandas, numpy and yfinance. Research only, not financial advice.
"""

import sys
from itertools import product

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
TICKER = 'SPY'
DATA_START = '2009-01-01'      # one extra year so the 200-day average is ready by 2010
SLIPPAGE = 0.0005              # 0.05% lost on every buy and every sell
TRADING_DAYS = 252             # trading days in a year, used to annualise

TRAIN = ('2010-01-01', '2017-12-31')
VALIDATE = ('2018-01-01', '2021-12-31')
TEST = ('2022-01-01', None)    # None = up to the latest day in the data

GRID = {
    'entry_rsi': [5, 10, 15, 20],
    'exit_ma': [3, 5, 10],
    'max_days': [5, 10],
}
TOP_N = 5


# ------------------------------------------------------------------ 1. data
def load_prices(csv_path=None):
    """Returns a table of daily Open, High, Low, Close, indexed by date."""
    if csv_path:
        df = pd.read_csv(csv_path, parse_dates=['Date'], index_col='Date')
        print(f'Loaded {len(df)} days from {csv_path}')
    else:
        import yfinance as yf
        df = yf.download(TICKER, start=DATA_START, auto_adjust=True, progress=False)
        # Newer yfinance versions return two header rows (field, ticker): keep only the field names.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        print(f'Downloaded {len(df)} days of {TICKER} from Yahoo Finance')
    df = df[['Open', 'High', 'Low', 'Close']].dropna().sort_index()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    if len(df) < 300:
        sys.exit('Not enough data: need at least 300 days.')
    print(f'Data from {df.index[0].date()} to {df.index[-1].date()}\n')
    return df


# ------------------------------------------------------------------ 2. indicators
def rsi(close, period=2):
    """RSI with Wilder's smoothing: near 0 = sold off hard, near 100 = rallied hard."""
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    # If there were no losses at all, RSI is 100.
    return out.where(avg_loss != 0, 100.0)


def add_indicators(df):
    """Adds every average and the RSI once, on the FULL data, so they are warmed up everywhere."""
    df = df.copy()
    df['sma200'] = df['Close'].rolling(200).mean()
    for n in GRID['exit_ma']:
        df[f'sma{n}'] = df['Close'].rolling(n).mean()
    df['rsi2'] = rsi(df['Close'], 2)
    return df


# ------------------------------------------------------------------ 3. the backtest
def backtest(df, entry_rsi, exit_ma, max_days):
    """
    Walks through the days one by one, like a real trader would.

    Returns:
      daily  - the strategy's return for each day (0 when not in the market)
      inpos  - True on days we hold SPY at the close
      trades - one row per trade (entry date, exit date, return)
    """
    opens = df['Open'].values
    closes = df['Close'].values
    sma200 = df['sma200'].values
    exit_sma = df[f'sma{exit_ma}'].values
    rsi2 = df['rsi2'].values
    n = len(df)

    daily = np.zeros(n)
    inpos = np.zeros(n, dtype=bool)
    trades = []

    holding = False      # do we own SPY right now?
    order = None         # 'buy' or 'sell' decided at yesterday's close, done at today's open
    entry_price = 0.0
    entry_i = 0
    days_held = 0

    for i in range(n):
        # ---- morning: carry out yesterday's order at today's OPEN
        if order == 'buy':
            entry_price = opens[i] * (1 + SLIPPAGE)          # we pay a little more than the open
            entry_i, days_held, holding = i, 0, True
            daily[i] = closes[i] / entry_price - 1            # from our buy price to today's close
        elif order == 'sell':
            exit_price = opens[i] * (1 - SLIPPAGE)            # we receive a little less than the open
            daily[i] = exit_price / closes[i - 1] - 1          # from yesterday's close to our sell price
            trades.append({'entry_date': df.index[entry_i], 'exit_date': df.index[i],
                           'return': exit_price / entry_price - 1, 'days': days_held, 'open': False})
            holding = False
        elif holding:
            daily[i] = closes[i] / closes[i - 1] - 1           # just held all day
        order = None

        # ---- evening: look at today's CLOSE and decide tomorrow's order
        if holding:
            days_held += 1
            inpos[i] = True
            if closes[i] > exit_sma[i] or days_held >= max_days:
                order = 'sell'
        else:
            ready = not np.isnan(sma200[i]) and not np.isnan(rsi2[i])
            if ready and closes[i] > sma200[i] and rsi2[i] < entry_rsi:
                order = 'buy'

    # A trade still open on the last day is valued at the last close (marked "open").
    if holding:
        trades.append({'entry_date': df.index[entry_i], 'exit_date': df.index[-1],
                       'return': closes[-1] / entry_price - 1, 'days': days_held, 'open': True})

    trades = pd.DataFrame(trades, columns=['entry_date', 'exit_date', 'return', 'days', 'open'])
    return pd.Series(daily, index=df.index), pd.Series(inpos, index=df.index), trades


def buy_and_hold(df, start, end):
    """Buy at the open of the first day of the period (with slippage) and hold to the end."""
    period = df.loc[start:end]
    daily = period['Close'].pct_change()
    daily.iloc[0] = period['Close'].iloc[0] / (period['Open'].iloc[0] * (1 + SLIPPAGE)) - 1
    inpos = pd.Series(True, index=period.index)
    total = period['Close'].iloc[-1] / (period['Open'].iloc[0] * (1 + SLIPPAGE)) - 1
    trades = pd.DataFrame([{'entry_date': period.index[0], 'exit_date': period.index[-1],
                            'return': total, 'days': len(period), 'open': True}])
    return daily, inpos, trades


# ------------------------------------------------------------------ 4. scoring one period
def score(daily, inpos, trades, start, end):
    """Measures the strategy using ONLY the days between start and end."""
    r = daily.loc[start:end]
    if len(r) < 2:
        return None
    equity = (1 + r).cumprod()
    years = len(r) / TRADING_DAYS
    cagr = equity.iloc[-1] ** (1 / years) - 1
    sharpe = r.mean() / r.std() * np.sqrt(TRADING_DAYS) if r.std() > 0 else 0.0
    max_dd = (equity / equity.cummax() - 1).min()

    # Trades are counted in the period where they were OPENED.
    t = trades[(trades['entry_date'] >= r.index[0]) & (trades['entry_date'] <= r.index[-1])]
    return {
        'CAGR': cagr,
        'Sharpe': sharpe,
        'MaxDD': max_dd,
        'Trades': len(t),
        'WinRate': (t['return'] > 0).mean() if len(t) else np.nan,
        'AvgTrade': t['return'].mean() if len(t) else np.nan,
        'InMarket': inpos.loc[start:end].mean(),
    }


def run(df, params, period):
    daily, inpos, trades = backtest(df, **params)
    return score(daily, inpos, trades, *period)


# ------------------------------------------------------------------ 5. printing
def fmt_row(label, s):
    def pct(x):
        return '     -' if pd.isna(x) else f'{x:>6.1%}'
    return (f'{label:<34}{pct(s["CAGR"])}  {s["Sharpe"]:>6.2f}  {pct(s["MaxDD"])}  {s["Trades"]:>6d}  '
            f'{pct(s["WinRate"])}  {pct(s["AvgTrade"]):>8}  {pct(s["InMarket"])}')


HEADER = (f'{"Settings":<34}{"CAGR":>6}  {"Sharpe":>6}  {"MaxDD":>6}  {"Trades":>6}  '
          f'{"Win%":>6}  {"AvgTrade":>8}  {"InMkt":>6}')


def label(p):
    return f'RSI<{p["entry_rsi"]:<2} exit>SMA{p["exit_ma"]:<2} max {p["max_days"]:>2}d'


def period_name(name, period, df):
    end = period[1] or str(df.index[-1].date())
    return f'{name} ({period[0]} to {end})'


# ------------------------------------------------------------------ 6. main program
def main():
    csv_path = sys.argv[1] if len(sys.argv) > 1 else None
    df = add_indicators(load_prices(csv_path))

    # Every combination of the settings: 4 x 3 x 2 = 24
    keys = list(GRID)
    combos = [dict(zip(keys, values)) for values in product(*GRID.values())]

    # ---- STEP 1: TRAIN - test all combinations, rank by Sharpe
    print('=' * 92)
    print(f'STEP 1 - TRAIN: {period_name("all " + str(len(combos)) + " combinations", TRAIN, df)}')
    print('=' * 92)
    train_results = [(p, run(df, p, TRAIN)) for p in combos]
    train_results.sort(key=lambda x: x[1]['Sharpe'], reverse=True)
    top = train_results[:TOP_N]
    print(f'Top {TOP_N} by Sharpe ratio:')
    print(HEADER)
    for p, s in top:
        print(fmt_row(label(p), s))

    # ---- STEP 2: VALIDATE - re-run only the top 5 on new years, pick the best Sharpe
    print('\n' + '=' * 92)
    print(f'STEP 2 - VALIDATE: {period_name("the same top " + str(TOP_N), VALIDATE, df)}')
    print('=' * 92)
    print(HEADER)
    val_results = [(p, run(df, p, VALIDATE)) for p, _ in top]
    for p, s in val_results:
        print(fmt_row(label(p), s))
    chosen, _ = max(val_results, key=lambda x: x[1]['Sharpe'])
    print(f'\nChosen settings (best Sharpe on validation): {label(chosen)}')

    # ---- STEP 3: TEST - run the chosen settings ONCE on years never used before
    print('\n' + '=' * 92)
    print(f'STEP 3 - TEST (run once): {period_name("chosen settings vs buy-and-hold", TEST, df)}')
    print('=' * 92)
    test_bot = run(df, chosen, TEST)
    test_bh = score(*buy_and_hold(df, *TEST), *TEST)
    print(HEADER)
    print(fmt_row('Bot: ' + label(chosen), test_bot))
    print(fmt_row(f'Buy and hold {TICKER}', test_bh))
    print('\nCAGR = yearly growth   Sharpe = return per unit of risk (higher is better)')
    print('MaxDD = worst fall from a peak   InMkt = share of days holding SPY')
    if test_bot['Sharpe'] > test_bh['Sharpe']:
        print('-> On the test years the bot had a BETTER Sharpe than buy-and-hold.')
    else:
        print('-> On the test years the bot did NOT beat buy-and-hold on Sharpe.')
    if test_bot['CAGR'] < test_bh['CAGR']:
        print('-> It grew more slowly than buy-and-hold (it is out of the market most of the time).')

    # ---- TODAY'S SIGNAL
    last = df.iloc[-1]
    triggered = last['Close'] > last['sma200'] and last['rsi2'] < chosen['entry_rsi']
    _, inpos, trades = backtest(df, **chosen)
    print('\n' + '=' * 92)
    print(f"TODAY'S SIGNAL ({df.index[-1].date()}, using the chosen settings)")
    print('=' * 92)
    print(f'Latest close:        {last["Close"]:.2f}')
    print(f'200-day average:     {last["sma200"]:.2f}  '
          f'({"above" if last["Close"] > last["sma200"] else "BELOW"}: uptrend filter '
          f'{"passed" if last["Close"] > last["sma200"] else "failed"})')
    print(f'RSI(2):              {last["rsi2"]:.1f}  (needs to be below {chosen["entry_rsi"]})')
    if inpos.iloc[-1]:
        t = trades.iloc[-1]
        print(f'The bot is already IN a trade (bought {t["entry_date"].date()}, {t["days"]} day(s) held, '
              f'{t["return"]:+.2%} so far).')
    elif triggered:
        print('Entry rule: TRIGGERED -> the bot would BUY at the next open.')
    else:
        print('Entry rule: not triggered -> no trade.')
    print('\nResearch only. Not financial advice.')


if __name__ == '__main__':
    main()
