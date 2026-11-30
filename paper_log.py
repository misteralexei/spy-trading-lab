"""
Paper-trading logger for the SPY model (Phase 9 of the plan).

Run it once per trading day, after the US market closes (after 16:00 Eastern, e.g. 17:00).
Running it again the same day is safe: it does not add a duplicate row.

Each run:
  1. Downloads SPY prices.
  2. Retrains the same logistic regression model on all past data.
  3. Records today's signal in paper_log.csv: invested (1) or cash (0) for the next trading day.
  4. Fills in the outcome of earlier signals once the next close is known.

It places NO orders. It only records what the model would have done, so you can
compare it with reality for at least 3 months before trusting it.
"""

import os

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
LOG_FILE = os.path.join(HERE, 'paper_log.csv')

TICKER = 'SPY'
START = '2010-01-01'
COST = 0.0015  # same assumption as the notebook: 0.15% per change of position

FEATURES = ['ret_1', 'ret_5', 'ret_10', 'ret_20', 'ma_ratio_20', 'ma_ratio_50',
            'vol_20', 'rsi_14', 'volume_chg_5']
COLUMNS = ['signal_date', 'close', 'prob_up', 'signal', 'next_close',
           'next_return', 'position_change', 'strategy_return']
NUMERIC = [c for c in COLUMNS if c != 'signal_date']


def load_prices():
    raw = yf.download(TICKER, start=START, auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)  # yfinance 1.x returns two header levels
    return raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()


def build_features(df):
    close = df['Close']
    f = pd.DataFrame(index=df.index)
    for n in [1, 5, 10, 20]:
        f[f'ret_{n}'] = close.pct_change(n)
    for n in [20, 50]:
        f[f'ma_ratio_{n}'] = close / close.rolling(n).mean() - 1
    f['vol_20'] = close.pct_change().rolling(20).std()
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    f['rsi_14'] = 100 - 100 / (1 + gain / loss)
    f['volume_chg_5'] = df['Volume'].pct_change(5)
    return f.replace([np.inf, -np.inf], np.nan)


def load_log():
    if os.path.exists(LOG_FILE):
        log = pd.read_csv(LOG_FILE)
        log['signal_date'] = pd.to_datetime(log['signal_date'])
        for col in NUMERIC:
            log[col] = pd.to_numeric(log[col], errors='coerce')
        return log
    return pd.DataFrame(columns=COLUMNS)


def main():
    df = load_prices()
    if df.empty:
        raise SystemExit('No price data downloaded. Try again later.')
    close = df['Close']

    # Train on rows whose next-day outcome is already known.
    feats = build_features(df)
    next_close = close.shift(-1)
    target = (next_close > close).astype(float).where(next_close.notna())
    train = feats.assign(target=target).dropna()
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[FEATURES], train['target'])

    # The model's signal for the move after the latest close.
    today = feats.dropna(subset=FEATURES).iloc[[-1]]
    today_date = today.index[0]
    prob_up = float(model.predict_proba(today[FEATURES])[0, 1])
    signal = int(prob_up > 0.5)

    log = load_log()

    # 1. Fill in the close that followed each earlier signal, once it is known.
    for i in log.index[log['next_close'].isna()]:
        later = close[close.index > log.at[i, 'signal_date']]
        if len(later):
            log.at[i, 'next_close'] = later.iloc[0]

    # 2. Add today's signal once. Running the script again today does nothing new.
    if today_date not in set(log['signal_date']):
        new_row = pd.DataFrame([{
            'signal_date': today_date,
            'close': close.loc[today_date],
            'prob_up': prob_up,
            'signal': signal,
            'next_close': np.nan,
        }])
        log = pd.concat([log, new_row], ignore_index=True)
        print(f'Logged a new signal for {today_date.date()}.')
    else:
        print(f'Signal for {today_date.date()} was already logged. Nothing new added.')

    # 3. Recalculate the derived columns for every row (same rules as the notebook).
    log = log.sort_values('signal_date').reset_index(drop=True)
    previous = log['signal'].shift(1).fillna(0)  # the first day starts in cash
    log['position_change'] = (log['signal'] - previous).abs()
    log['next_return'] = log['next_close'] / log['close'] - 1
    log['strategy_return'] = log['signal'] * log['next_return'] - COST * log['position_change']

    log.to_csv(LOG_FILE, index=False, columns=COLUMNS, date_format='%Y-%m-%d')

    # Summary
    known = log.dropna(subset=['strategy_return'])
    print(f'\nLog file: {LOG_FILE}')
    print(f'Signals logged: {len(log)} | with a known outcome: {len(known)}')
    if len(known):
        model_ret = (1 + known['strategy_return']).prod() - 1
        bh_ret = (1 + known['next_return']).prod() - 1
        went_up = known['next_close'] > known['close']
        model_correct = (known['prob_up'] > 0.5) == went_up
        print(f'Model return after costs: {model_ret:+.2%}')
        print(f'Buy and hold, same days:  {bh_ret:+.2%}')
        print(f'Direction accuracy: {model_correct.mean():.1%} | always-up accuracy: {went_up.mean():.1%}')
    print(f'\nSignal after the {today_date.date()} close (for the next trading day): '
          f'{"INVESTED" if signal else "CASH"} (probability of up: {prob_up:.1%})')
    print('No orders were placed. This is a record only.')


if __name__ == '__main__':
    main()
