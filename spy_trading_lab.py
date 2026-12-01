"""
SPY Trading Lab  (SPY = the ETF that follows the S&P 500, easy to trade at any broker)

PRICE DATA (top of the window), three sources, all from Yahoo Finance, regular market hours:
  - SPY 5-minute bars: the last 60 days (favored: the freshest and most detailed).
  - SPY hourly bars: the last 2 years.
  - SPY daily bars: since 1993 (the most history, the classic setting for the buy-the-dip rule).
  - Every download is added to a saved archive on the D: drive, so the 5-minute and hourly
    history keeps growing each time the lab runs.
  - "Use the last" chooses how much history the tabs use.
  - The data is cleaned before use: unfinished bars, impossible prices and one-bar spikes are removed.
  - With "Refresh every 5 minutes" ticked, the newest prices are downloaded every 5 minutes.

TAB 1 - AI MODELS (evolution), on 5-minute or hourly bars
  - Tick the inputs, choose what to predict, the goal, and the size of the run.
  - Each generation trains many models; the best ones are kept, changed a little, and tried again.
  - The best models are saved automatically and the next run starts from them.

TAB 2 - SIMPLE RULE (buy the dip), the RSI(2) method:
  - Buy when the price is above its long average AND the 2-bar RSI is very low.
  - Sell when the price closes above a short average, or after a maximum number of bars.
  - Signals at the close of a bar, trades at the NEXT bar's open (no peeking ahead).
  - Learn on the first 70% of the data, choose on the next 15%, final test once on the last 15%.
  - Shows the rule's signal right now, updated with every price refresh.

Start it by double-clicking "SPY Trading Lab.bat" in this folder, or:
    python spy_trading_lab.py

Research only. Not financial advice.
"""

import glob
import json
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime
from itertools import product
from tkinter import ttk

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(HERE, 'spy_trading_lab')
MEMORY_FILE = os.environ.get('SPY_LAB_MEMORY', os.path.join(LAB_DIR, 'saved_best_models.json'))
RESULTS_DIR = os.environ.get('SPY_LAB_RESULTS', os.path.join(LAB_DIR, 'run_results'))
DATA_DIR = os.environ.get('SPY_LAB_DATA', os.path.join(LAB_DIR, 'price_data'))

TICKER = 'SPY'           # the S&P 500 ETF
NY = 'America/New_York'
THRESH = 0.002           # a "big move" in 3 hours is more than 0.2% (scaled for longer times, see thresh_for)
HORIZON_H = 3            # news inputs look 3 hours ahead / back
# How far ahead the AI predicts: (label, market hours, market days, clock hours).
# 3 hours = 3 MARKET hours (the market is open 6.5 hours a day). A day = same time on the next market day.
# 12 hours = 12 CLOCK hours: the market is always closed by then, so it is the next opening price
# (usually the next morning at 9:30; on Friday, Monday's opening price).
HORIZONS = {'3h': ('3 hours', 3, None, None), '12h': ('12 hours', None, None, 12),
            '1d': ('Next day', None, 1, None), '3d': ('3 days', None, 3, None)}
BARS_PER_DAY = {'5m': 78, '1h': 7}   # Yahoo hourly bars: 9:30, 10:30 ... 15:30 (the last one is 30 minutes)


def horizon_bars(h, tf):
    """Bars ahead. For clock hours the number varies, so this is the most it can be (used as a safety gap)."""
    _, hours, days, clock = HORIZONS[h]
    if clock:
        return BARS_PER_DAY[tf]
    return days * BARS_PER_DAY[tf] if days else bars(hours, tf)


def horizon_hours(h):
    _, hours, days, clock = HORIZONS[h]
    return clock or (days * 6.5 if days else hours)


def clock_change(df, tf, hours):
    """Change from each bar's close to the first price traded at least `hours` clock hours later (forward),
    and from the last price at least `hours` before to this close (backward)."""
    start = df.index.as_unit('ns').asi8
    end = start + TIMEFRAMES[tf]['minutes'] * 60_000_000_000
    step = int(hours * 3_600_000_000_000)
    o, c = df['Open'].values, df['Close'].values
    j = np.searchsorted(start, end + step, side='left')
    fwd = np.full(len(df), np.nan)
    ok = j < len(df)
    fwd[ok] = o[j[ok]] / c[ok] - 1
    jb = np.searchsorted(end, end - step, side='right') - 1
    back = np.full(len(df), np.nan)
    okb = jb >= 0
    back[okb] = c[okb] / c[jb[okb]] - 1
    return pd.Series(fwd, index=df.index), pd.Series(back, index=df.index)


def thresh_for(h):
    """A "big move" grows with the time ahead: 0.2% in 3 hours, about 0.3% in a day, 0.5% in 3 days."""
    return THRESH * math.sqrt(horizon_hours(h) / 3)


def horizon_text(h):
    return {'3h': 'in 3 hours', '12h': 'in 12 hours', '1d': 'next day', '3d': 'in 3 days'}[h]
COST = 0.0005            # 0.05% lost on every buy and every sell (slippage, as in the SPY bot)
N_ELITE = 20
N_JOBS = max(1, (os.cpu_count() or 2) - 2)
LIVE_EVERY_MS = 5 * 60 * 1000
REFRESH_AFTER_CLOSE_S = 30   # refresh 30 seconds after each 5-minute bar closes (Yahoo needs a moment)
WATCH_FILE = os.environ.get('SPY_LAB_WATCH', os.path.join(LAB_DIR, 'alert_settings.json'))

TIMEFRAMES = {
    # full = how much Yahoo gives at most; quick = what a 5-minute refresh downloads.
    # minutes = market minutes per bar (a market day is 6.5 hours = 390 minutes).
    '5m': {'label': 'SPY 5-minute, 60 days + archive', 'short': '5-minute', 'minutes': 5,
           'full': '60d', 'quick': '5d', 'spike': 0.03, 'ai': True},
    '1h': {'label': 'SPY hourly, 2 years + archive', 'short': 'hourly', 'minutes': 60,
           'full': '730d', 'quick': '1mo', 'spike': 0.05, 'ai': True},
    '1d': {'label': 'SPY daily, since 1993', 'short': 'daily', 'minutes': 390,
           'full': 'max', 'quick': '1mo', 'spike': 0.15, 'ai': False},
}
HISTORY = {'All': None, '20 years': 7305, '10 years': 3652, '5 years': 1826, '2 years': 730, '1 year': 365,
           '6 months': 182, '3 months': 91, '1 month': 30}

# ---------------------------------------------------------------- news calendar
# Official dates from federalreserve.gov and bls.gov (read 2026-11-29).
FOMC = ['2024-07-31', '2024-09-18', '2024-11-07', '2024-12-18', '2025-01-29', '2025-03-19',
        '2025-05-07', '2025-06-18', '2025-07-30', '2025-09-17', '2025-10-29', '2025-12-10',
        '2026-01-28', '2026-03-18', '2026-04-29', '2026-06-17', '2026-07-29', '2026-09-16',
        '2026-10-28', '2026-12-09']
CPI = ['2024-07-11', '2024-08-14', '2024-09-11', '2024-10-10', '2024-11-13', '2024-12-11',
       '2025-01-15', '2025-02-12', '2025-03-12', '2025-04-10', '2025-05-13', '2025-06-11',
       '2025-07-15', '2025-08-12', '2025-09-11', '2025-10-24', '2025-12-18', '2026-01-13',
       '2026-02-13', '2026-03-11', '2026-04-10', '2026-05-12', '2026-06-10', '2026-07-14',
       '2026-08-12', '2026-09-11', '2026-10-14', '2026-11-10', '2026-12-10']
NFP = ['2024-07-05', '2024-08-02', '2024-09-06', '2024-10-04', '2024-11-01', '2024-12-06',
       '2025-01-10', '2025-02-07', '2025-03-07', '2025-04-04', '2025-05-02', '2025-06-06',
       '2025-07-03', '2025-08-01', '2025-09-05', '2025-11-20', '2025-12-16', '2026-01-09',
       '2026-02-11', '2026-03-06', '2026-04-03', '2026-05-08', '2026-06-05', '2026-07-02',
       '2026-08-07', '2026-09-04', '2026-10-02', '2026-11-06', '2026-12-04']

# ---------------------------------------------------------------- AI inputs (all measured in market hours:
# the market is open 6.5 hours a day, so "last 12 hours" is about 2 market days)
INPUT_GROUPS = {
    'Price change': [
        ('ret_1', 'Change over the last 1 hour'),
        ('ret_3', 'Change over the last 3 hours'),
        ('ret_6', 'Change over the last 6 hours (~1 day)'),
        ('ret_12', 'Change over 12 hours (~2 days)'),
        ('ret_24', 'Change over 24 hours (~4 days)'),
        ('ma_ratio_12', 'Distance from 12-hour average'),
        ('ma_ratio_48', 'Distance from 48-hour average'),
        ('rsi_14', 'RSI of the last 14 bars'),
    ],
    'Volatility (how much it moves)': [
        ('abs_ret_1', 'Size of the last 1-hour move'),
        ('abs_ret_3', 'Size of the last 3-hour move'),
        ('vol_6', 'Volatility, last ~1 day'),
        ('vol_24', 'Volatility, last ~4 days'),
        ('vol_72', 'Volatility, last ~11 days'),
        ('vol_ratio', 'Short vs long volatility'),
        ('range_1', 'High-low range of the last hour'),
        ('range_avg_12', 'Average 1-hour range, ~2 days'),
    ],
    'Volume': [
        ('vol_chg_12', 'Volume change over ~2 days'),
        ('volume_rel_24', 'Volume vs its ~4-day average'),
    ],
    'Time and calendar': [
        ('hour', 'Hour of the day'),
        ('weekday', 'Day of the week'),
        ('month', 'Month of the year'),
        ('turn_of_month', 'Turn of the month'),
        ('days_to_month_end', 'Market days left in month'),
    ],
    'News (Fed, inflation, jobs releases)': [
        ('hrs_to_event', 'Hours until the next release'),
        ('hrs_since_event', 'Hours since the last release'),
        ('event_next_3h', 'Any release in the next 3 hours'),
        ('fomc_next_3h', 'Fed decision in the next 3 hours'),
        ('cpi_next_3h', 'Inflation report in the next 3 hours'),
        ('nfp_next_3h', 'Jobs report in the next 3 hours'),
        ('event_next_24h', 'Any release in the next 24 hours'),
        ('event_last_3h', 'A release in the last 3 hours'),
    ],
}
ALL_FEATS = [k for items in INPUT_GROUPS.values() for k, _ in items]
FEAT_LABEL = {k: lab for items in INPUT_GROUPS.values() for k, lab in items}
NEWS_FEATS = [k for k, _ in INPUT_GROUPS['News (Fed, inflation, jobs releases)']]

TARGETS = {
    'vol': 'Big move or quiet',
    'dir': 'Up, down or sideways',
    'updown': 'Up or down only',
}
SHORT_NAME = {'vol': 'Big move or quiet', 'dir': 'Up, down or sideways', 'updown': 'Up or down only'}
CHANCE = {'vol': 0.5, 'dir': 1 / 3, 'updown': 0.5}

GOALS = {
    'steady': 'Steady profit (every third)',
    'profit': 'Most profit (after costs)',
    'score': 'Most correct guesses',
}
GOAL_NAME = {'profit': 'profit', 'steady': 'steady profit', 'score': 'correct guesses'}
MONEY_GOALS = ('profit', 'steady')
N_BLOCKS = 3   # steady profit = profit of the worst of 3 equal time blocks

# Plain names for the three kinds of AI model (the short codes are kept inside the saved files).
KIND_NAME = {'logit': 'Simple formula', 'lgbm': 'Decision trees', 'mlp': 'Neural network'}
ALL_KINDS = ('logit', 'lgbm', 'mlp')
# Measured on this PC (SPY 5-minute data): seconds to train one model of each kind.
KIND_SECONDS = {'logit': 0.014, 'lgbm': 0.10, 'mlp': 0.56}

RANGES = {'C': (1e-3, 10), 'lr': (0.01, 0.1), 'lr_init': (1e-4, 1e-2), 'alpha': (1e-5, 1e-1),
          'n': (50, 300), 'leaves': (4, 32), 'mcs': (20, 200), 'h': (4, 64)}
LOG_SCALE = {'C', 'alpha', 'lr_init'}
DEFAULT_NN = {'h': (4, 64), 'layers': 1}   # neural network: neurons per layer (from, to), number of layers
MAX_NEURONS, MAX_LAYERS = 512, 3


def nn_parameters(n_inputs, neurons, layers, n_classes=2):
    """How many numbers (weights) a neural network with this shape learns."""
    out = 1 if n_classes == 2 else n_classes
    hidden = n_inputs * neurons + neurons + (layers - 1) * (neurons * neurons + neurons)
    return hidden + neurons * out + out


def ranges_for(nn):
    return dict(RANGES, h=tuple(nn['h']))
INTS = {'n', 'leaves', 'mcs', 'h'}

# Simple rule (buy the dip) default settings to try
RULE_GRID = {'entry_rsi': [5, 10, 15, 20], 'exit_ma': [3, 5, 10], 'max_bars': [5, 10]}
RULE_TREND = 200
RULE_TOP = 5


def metric_of(goal):
    return {'profit': 'pnl', 'steady': 'steady'}.get(goal, 'bacc')


def mem_key(target, goal, tf='5m', horizon='3h'):
    """Each prediction type, goal, price source and time ahead has its own saved models.
    3 hours keeps the names used before, so the models saved earlier are still found."""
    return f'SPY_{target}_{goal}_{tf}' + ('' if horizon == '3h' else f'_{horizon}')


def bars(hours, tf):
    """How many bars make this many market hours."""
    return max(1, int(round(hours * 60 / TIMEFRAMES[tf]['minutes'])))


def kind_name(k):
    return KIND_NAME.get(k, k)


def inputs_text(cols):
    return ', '.join(FEAT_LABEL.get(c, c) for c in cols)


# ================================================================ price data: download, archive, cleaning
_locks = {tf: threading.RLock() for tf in TIMEFRAMES}   # one download at a time per source


def archive_path(tf):
    return os.path.join(DATA_DIR, f'spy_{tf}.csv')


def read_archive(tf):
    path = archive_path(tf)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0)
    # A damaged line (for example from two lab windows saving at the same moment) is skipped, not fatal.
    idx = pd.to_datetime(pd.Series(df.index.astype(str)), utc=True, errors='coerce')
    ok = idx.notna().values
    df = df[ok].apply(pd.to_numeric, errors='coerce')
    df.index = pd.DatetimeIndex(idx[ok]).tz_convert(NY)
    return df


def download(tf, period):
    import yfinance as yf
    raw = yf.download(TICKER, period=period, interval=tf, auto_adjust=True, progress=False)
    if raw is None or raw.empty:
        raise RuntimeError('Yahoo Finance sent no data.')
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']]
    if raw.index.tz is None:
        # Daily bars come as plain dates: they are New York market days.
        raw.index = raw.index.tz_localize(NY if tf == '1d' else 'UTC')
    raw.index = raw.index.tz_convert(NY)
    return raw


def bar_end(index, tf):
    """When each bar is finished. A daily bar is finished at the 4 pm New York close."""
    if tf == '1d':
        return index.normalize() + pd.Timedelta(hours=16)
    return index + pd.Timedelta(minutes=TIMEFRAMES[tf]['minutes'])


def clean_bars(df, tf):
    """Makes the bars trustworthy. Returns the clean bars and how many of each problem were removed."""
    rep = {}
    df = df[~df.index.duplicated(keep='last')].sort_index()
    ohlc = ['Open', 'High', 'Low', 'Close']
    bad = df[ohlc].isna().any(axis=1) | (df[ohlc] <= 0).any(axis=1)
    rep['bad prices'] = int(bad.sum())
    df = df[~bad].copy()
    df['Volume'] = df['Volume'].fillna(0)
    # High must be the highest and Low the lowest price of the bar.
    df['High'] = df[['High', 'Open', 'Close']].max(axis=1)
    df['Low'] = df[['Low', 'Open', 'Close']].min(axis=1)
    # One-bar spikes: a jump that is fully undone on the next bar is a bad print, not a real move.
    lim = TIMEFRAMES[tf]['spike']
    c = df['Close']
    r1, r2 = c / c.shift() - 1, c.shift(-1) / c - 1
    spike = (r1.abs() > lim) & (r2.abs() > lim) & (np.sign(r1) != np.sign(r2))
    rep['spikes'] = int(spike.sum())
    df = df[~spike]
    # The newest bar is often still forming: it is not finished, so it is not used.
    unfinished = bar_end(df.index, tf) > pd.Timestamp.now(tz=NY)
    rep['unfinished'] = int(unfinished.sum())
    return df[~unfinished], rep


def update_archive(tf, period):
    """Downloads the newest bars, adds them to the saved archive, cleans everything and saves it.
    Returns (clean bars, cleaning report, (time, price) of the very latest trade, download error or '')."""
    with _locks[tf]:
        old = read_archive(tf)
        err, live = '', None
        try:
            new = download(tf, period)
            live = (new.index[-1], float(new['Close'].iloc[-1]))
            merged = new if old is None else pd.concat([old, new])
        except Exception as e:  # no internet: use what is saved
            if old is None:
                raise RuntimeError(f'Could not download SPY prices and nothing is saved yet ({e}).')
            err, merged = f'{type(e).__name__}: {e}', old
        clean, rep = clean_bars(merged, tf)
        if len(clean) < 1500:
            raise RuntimeError(f'Only {len(clean)} clean {TIMEFRAMES[tf]["short"]} bars: not enough to work with.')
        os.makedirs(DATA_DIR, exist_ok=True)
        # Saved through a temporary file. If another open lab window is saving the same file right now,
        # wait a little and try again; if it is still busy, the bars are simply saved at the next refresh.
        tmp = archive_path(tf) + f'.{os.getpid()}.tmp'
        clean.to_csv(tmp)
        for _ in range(10):
            try:
                os.replace(tmp, archive_path(tf))
                break
            except PermissionError:
                time.sleep(0.5)
        else:
            try:
                os.remove(tmp)
            except OSError:
                pass
        return clean, rep, live, err


def data_summary(df, rep, tf, err=''):
    d0, d1 = df.index[0], df.index[-1]
    days = (d1 - d0).days
    last = f'{d1:%Y-%m-%d}' if tf == '1d' else f'{d1:%Y-%m-%d %H:%M} New York time'
    txt = (f'{len(df):,} clean SPY {TIMEFRAMES[tf]["short"]} bars, {d0:%Y-%m-%d} to {last} '
           f'({days:,} days, saved archive grows with every refresh). '
           f'Removed: {rep["unfinished"]} unfinished bar, {rep["bad prices"]} bad prices, {rep["spikes"]} spikes.')
    if err:
        txt += f'  Download problem, using what is saved: {err}'
    return txt


# ================================================================ AI data (inputs and answers)
def event_times(dates, hhmm):
    return pd.DatetimeIndex(pd.to_datetime([f'{d} {hhmm}' for d in dates])).tz_localize(NY).as_unit('ns')


def build_data(df, tf, horizon='3h'):
    k = lambda h: bars(h, tf)
    c, h, lo, v = df['Close'], df['High'], df['Low'], df['Volume']
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in [1, 3, 6, 12, 24]:
        f[f'ret_{n}'] = c.pct_change(k(n))
    f['abs_ret_1'] = f['ret_1'].abs()
    f['abs_ret_3'] = f['ret_3'].abs()
    for n in [6, 24, 72]:
        f[f'vol_{n}'] = r.rolling(k(n)).std()
    f['vol_ratio'] = f['vol_6'] / f['vol_72']
    range_1h = (h.rolling(k(1)).max() - lo.rolling(k(1)).min()) / c
    f['range_1'] = range_1h
    f['range_avg_12'] = range_1h.rolling(k(12)).mean()
    for n in [12, 48]:
        f[f'ma_ratio_{n}'] = c / c.rolling(k(n)).mean() - 1
    d = c.diff()
    g = d.clip(lower=0).rolling(14).mean()
    l = (-d.clip(upper=0)).rolling(14).mean()
    f['rsi_14'] = 100 - 100 / (1 + g / l)
    vh = v.rolling(k(1)).sum()                 # volume of the last hour
    f['vol_chg_12'] = vh / vh.shift(k(12)) - 1
    f['volume_rel_24'] = vh / vh.rolling(k(24)).mean()
    f['hour'] = df.index.hour
    f['weekday'] = df.index.day_of_week
    # Calendar. Market days are counted as Monday to Friday, so they are known in advance (no peeking ahead).
    # Turn of the month = the last market day of a month and the first 3 of the next (historically stronger days).
    day = df.index.tz_localize(None).normalize().values.astype('datetime64[D]')
    month_start = day.astype('datetime64[M]').astype('datetime64[D]')
    next_month = (day.astype('datetime64[M]') + 1).astype('datetime64[D]')
    days_left = np.busday_count(day + 1, next_month)
    day_number = np.busday_count(month_start, day) + 1
    f['month'] = df.index.month
    f['days_to_month_end'] = days_left
    f['turn_of_month'] = ((days_left == 0) | (day_number <= 3)).astype(int)

    # News: the decision is made at the bar's close (bar start + bar length).
    hour_ns = 3_600_000_000_000
    tv = (df.index + pd.Timedelta(minutes=TIMEFRAMES[tf]['minutes'])).as_unit('ns').asi8
    events = {'fomc': event_times(FOMC, '14:00'), 'cpi': event_times(CPI, '08:30'),
              'nfp': event_times(NFP, '08:30')}
    ev = events['fomc'].append(events['cpi']).append(events['nfp']).sort_values().asi8
    j = np.searchsorted(ev, tv, side='left')
    to_next = np.where(j < len(ev), (ev[np.minimum(j, len(ev) - 1)] - tv) / hour_ns, 999)
    since = np.where(j > 0, (tv - ev[np.maximum(j - 1, 0)]) / hour_ns, 999)
    f['hrs_to_event'] = np.minimum(to_next, 168)
    f['hrs_since_event'] = np.minimum(since, 168)
    f['event_next_3h'] = (to_next < HORIZON_H).astype(int)
    f['event_next_24h'] = (to_next < 24).astype(int)
    f['event_last_3h'] = (since <= HORIZON_H).astype(int)
    for name, times in events.items():
        e = times.asi8
        jj = np.searchsorted(e, tv, side='left')
        dd = np.where(jj < len(e), (e[np.minimum(jj, len(e) - 1)] - tv) / hour_ns, 999)
        f[f'{name}_next_3h'] = (dd < HORIZON_H).astype(int)

    hb, th = horizon_bars(horizon, tf), thresh_for(horizon)
    clock = HORIZONS[horizon][3]
    if clock:
        fwd, past = clock_change(df, tf, clock)
    else:
        fwd, past = c.shift(-hb) / c - 1, c.pct_change(hb)
    y_vol = (fwd.abs() > th).astype(float).where(fwd.notna())
    y_dir = pd.Series(np.select([fwd > th, fwd < -th], [2, 0], default=1),
                      index=df.index).astype(float).where(fwd.notna())
    y_updown = (fwd > 0).astype(float).where(fwd.notna())
    # past_ret (the change over the same time back) is only for the simple comparison rules, not an AI input.
    return (f.assign(y_vol=y_vol, y_dir=y_dir, y_updown=y_updown, move=fwd.abs(), nb=c.pct_change().shift(-1),
                     past_ret=past)
            .replace([np.inf, -np.inf], np.nan).dropna())


def split(data, gap):
    """Learning 70%, choosing 15%, final test 15%, in time order, with a gap so answers never overlap."""
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    return data.iloc[:i1 - gap], data.iloc[i1:i2 - gap], data.iloc[i2:]


# ================================================================ AI models
def random_genome(rng, n_feats, kinds=ALL_KINDS, nn=DEFAULT_NN):
    mask = [bool(x) for x in (rng.random(n_feats) < 0.5)]
    if not any(mask):
        mask[int(rng.integers(n_feats))] = True
    g = {'kind': str(rng.choice(list(kinds))), 'mask': mask, 'layers': int(nn['layers'])}
    for key, (lo, hi) in ranges_for(nn).items():
        if key in INTS:
            g[key] = int(rng.integers(lo, hi + 1))
        elif key in LOG_SCALE:
            g[key] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        else:
            g[key] = float(rng.uniform(lo, hi))
    return g


DEFAULT_VARIATION = 20   # % : how different each new model is from the best model it is copied from


def variation_rates(variation):
    """variation (1-100 %) -> (typical change of each setting, chance to switch each input,
    chance to change the kind of model). 20% gives the original values (0.2, 6%, 5%)."""
    v = min(max(float(variation), 1.0), 100.0)
    return v / 100, min(0.5, 0.06 * v / 20), min(0.5, 0.05 * v / 20)


def mutate(rng, parent, n_feats, variation=DEFAULT_VARIATION, kinds=ALL_KINDS, nn=DEFAULT_NN):
    sigma, flip, kind_p = variation_rates(variation)
    g = {'kind': parent['kind'], 'mask': list(parent['mask']), 'layers': int(nn['layers'])}
    for key, (lo, hi) in ranges_for(nn).items():
        v = parent[key]
        if rng.random() < 0.5:
            v = v * math.exp(rng.normal(0, sigma))
        v = min(max(v, lo), hi)
        g[key] = int(round(v)) if key in INTS else float(v)
    for i in range(n_feats):
        if rng.random() < flip:
            g['mask'][i] = not g['mask'][i]
    if not any(g['mask']):
        g['mask'][int(rng.integers(n_feats))] = True
    if rng.random() < kind_p:
        g['kind'] = str(rng.choice(list(kinds)))
    return g


def make_model(g):
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb
    if g['kind'] == 'logit':
        return make_pipeline(StandardScaler(), LogisticRegression(C=g['C'], max_iter=3000))
    if g['kind'] == 'lgbm':
        return lgb.LGBMClassifier(n_estimators=g['n'], learning_rate=g['lr'], num_leaves=g['leaves'],
                                  min_child_samples=g['mcs'], subsample=0.8, subsample_freq=1,
                                  random_state=0, verbose=-1, n_jobs=1)
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(int(g['h']),) * int(g.get('layers', 1)), alpha=g['alpha'],
                                       learning_rate_init=g['lr_init'], max_iter=100,
                                       early_stopping=True, random_state=0))


def pnl_of(pos, df):
    """Total profit after costs, and the profit of each of N_BLOCKS equal time blocks."""
    pos = pd.Series(pos, index=df.index)
    turnover = pos.diff().abs().fillna(pos.abs())
    per_bar = (pos * df['nb'] - COST * turnover).values
    blocks = [float(b.sum()) for b in np.array_split(per_bar, N_BLOCKS)]
    return {'pnl': float(per_bar.sum()), 'steady': min(blocks), 'blocks': blocks,
            'trades': int((turnover > 0).sum())}


def score(pred, df, target):
    from sklearn.metrics import balanced_accuracy_score
    pred = np.asarray(pred).astype(int)
    y = df['y'].astype(int).values
    out = {'bacc': float(balanced_accuracy_score(y, pred)), 'acc': float((pred == y).mean())}
    if target == 'vol':
        move = df['move'].values
        out['said_big'] = float(pred.mean())
        out['move_big'] = float(move[pred == 1].mean()) if (pred == 1).any() else float('nan')
        out['move_quiet'] = float(move[pred == 0].mean()) if (pred == 0).any() else float('nan')
    elif target == 'dir':
        out.update(pnl_of(np.select([pred == 2, pred == 0], [1, -1], default=0), df))
        out['said_sideways'] = float((pred == 1).mean())
    else:  # updown: always in the market, long if UP, short if DOWN
        out.update(pnl_of(np.where(pred == 1, 1, -1), df))
        out['said_up'] = float(pred.mean())
    return out


def evaluate(g, feats, target, fit_df, eval_df):
    import warnings
    warnings.filterwarnings('ignore')
    try:
        cols = [f for f, m in zip(feats, g['mask']) if m]
        m = make_model(g).fit(fit_df[cols], fit_df['y'].astype(int))
        res = score(m.predict(eval_df[cols]), eval_df, target)
        res['inputs'] = cols
        return res
    except Exception:
        return None


def baselines(fit_df, df, target, horizon='3h'):
    out = {}
    hour_rate = fit_df.groupby('hour')['y'].mean()
    th, back = thresh_for(horizon), HORIZONS[horizon][0].lower().replace('next day', '1 day')
    if target == 'vol':
        out['Always BIG'] = score(np.ones(len(df)), df, target)
        out[f'Last {back} moved > {th:.2%}'] = score((df['past_ret'].abs() > th).values, df, target)
        hour_rule = (df['hour'].map(hour_rate).fillna(0) > 0.5).values
        out['Usually-busy hour of day'] = score(hour_rule, df, target)
        out['Usually-busy hour OR news coming'] = score(hour_rule | (df['event_next_3h'].values == 1), df, target)
    elif target == 'dir':
        out['Always SIDEWAYS (never trade)'] = score(np.ones(len(df)), df, target)
        out['Always UP'] = score(np.full(len(df), 2), df, target)
        out[f'Repeat last {back} direction'] = score(
            np.select([df['past_ret'] > th, df['past_ret'] < -th], [2, 0], default=1), df, target)
    else:
        out['Always UP (buy and hold)'] = score(np.ones(len(df)), df, target)
        out[f'Repeat last {back} direction'] = score((df['past_ret'] > 0).values, df, target)
        out['Usual direction for this hour'] = score((df['hour'].map(hour_rate).fillna(0.5) > 0.5).values, df, target)
    return out


# ================================================================ saved best models (between runs)
# Models are saved and ranked by their CHOOSING-period score only, never by the final test.
def load_memory():
    try:
        with open(MEMORY_FILE, encoding='utf-8') as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def save_memory(key, models, generations_added, started_fresh):
    if not models:
        return
    mem = load_memory()
    old = mem.get(key, {}) if not started_fresh else {}
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    original = old.get('original') or (None if started_fresh else find_original_in_results(key)) \
        or dict(models[0], saved=now)
    mem[key] = {'models': models, 'runs': old.get('runs', 0) + 1,
                'generations': old.get('generations', 0) + generations_added,
                'updated': now, 'original': original}
    os.makedirs(os.path.dirname(MEMORY_FILE), exist_ok=True)
    with open(MEMORY_FILE, 'w', encoding='utf-8') as fh:
        json.dump(mem, fh, indent=2)


def find_original_in_results(key):
    """For saved models made before the first model was recorded: the best model of the last fresh run."""
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, f'*_{key}.json')), reverse=True):
        try:
            with open(path, encoding='utf-8') as fh:
                r = json.load(fh)
        except (OSError, ValueError):
            continue
        if r.get('started_from_memory') == 0 and r.get('elites'):
            stamp = os.path.basename(path)[:13]
            return dict(r['elites'][0], saved=f'{stamp[:4]}-{stamp[4:6]}-{stamp[6:8]} {stamp[9:11]}:{stamp[11:13]}')
    return None


def reset_memory():
    """Moves the saved-models file aside as a backup, so every run starts fresh again."""
    if os.path.exists(MEMORY_FILE):
        backup = MEMORY_FILE.replace('.json', f'_backup_{datetime.now():%Y%m%d_%H%M%S}.json')
        os.replace(MEMORY_FILE, backup)
        return backup
    return None


def pack_elites(elites, feats):
    out = []
    for b, g, _ in elites:
        saved = {k: v for k, v in g.items() if k != 'mask'}
        saved['inputs'] = [f for f, m in zip(feats, g['mask']) if m]
        saved['selection_score'] = round(float(b), 5)
        out.append(saved)
    return out


def unpack_saved(saved_models, feats):
    """Turns saved models back into genomes. Inputs that are not ticked now are dropped."""
    genomes = []
    for s in saved_models:
        mask = [f in s.get('inputs', []) for f in feats]
        if any(mask):
            g = {k: v for k, v in s.items() if k not in ('inputs', 'selection_score', 'saved')}
            g['mask'] = mask
            genomes.append(g)
    return genomes


# ================================================================ the AI search (runs in a background thread)
def run_search(data, tf, target, feats, n_gens, n_per_gen, send, stop, seeds=(), goal='score',
               variation=DEFAULT_VARIATION, kinds=ALL_KINDS, nn=DEFAULT_NN, report=True, holdout=None,
               horizon='3h'):
    """report=False: used by "Train until profitable". Nothing is saved; the result is returned
    (None if stopped) instead of being sent to the window."""
    from joblib import Parallel, delayed
    mk, key = metric_of(goal), mem_key(target, goal, tf, horizon)
    rng = np.random.default_rng(int(time.time()) % 100000)
    d = data.assign(y=data[f'y_{target}'])
    if holdout is None:
        train, val, test = split(d, horizon_bars(horizon, tf))
    else:
        # Walk-forward: learn and choose on all the past bars given, test on the next period (holdout).
        gap = horizon_bars(horizon, tf)
        i1 = int(0.82 * len(d))
        train, val = d.iloc[:i1 - gap], d.iloc[i1:]
        test = holdout.assign(y=holdout[f'y_{target}'])
    send(('info', f'{TIMEFRAMES[tf]["short"].capitalize()} bars - learning: {len(train):,}  |  '
                  f'choosing: {len(val):,}  |  final test: {len(test):,} '
                  f'({test.index[0].date()} to {test.index[-1].date()})'))
    # Saved models are fitted to the neural network size chosen for this run.
    lo, hi = nn['h']
    seeds = [dict(g, h=int(min(max(g.get('h', lo), lo), hi)), layers=int(nn['layers'])) for g in list(seeds)[:n_per_gen]]
    elites, history, t0, done_total = [], [], time.time(), 0
    total = n_gens * n_per_gen
    with Parallel(n_jobs=N_JOBS, return_as='generator') as par:
        for gen in range(1, n_gens + 1):
            if gen == 1:
                new = seeds + [random_genome(rng, len(feats), kinds, nn) for _ in range(n_per_gen - len(seeds))]
            else:
                new = [mutate(rng, elites[int(rng.integers(len(elites)))][1], len(feats), variation, kinds, nn)
                       for _ in range(n_per_gen)]
            scored = []
            for i, (g, res) in enumerate(zip(new, par(delayed(evaluate)(g, feats, target, train, val) for g in new))):
                if stop.is_set():
                    if report:
                        send(('stopped', gen - 1, key, pack_elites(elites, feats), not seeds))
                    return None
                done_total += 1
                if res is not None:
                    scored.append((res[mk], g, res))
                if i % 10 == 0 or i == n_per_gen - 1:
                    elapsed = time.time() - t0
                    eta = elapsed / done_total * (total - done_total)
                    send(('model', gen, i + 1, n_per_gen, done_total, total, eta))
            pool = elites + scored
            pool.sort(key=lambda t: t[0], reverse=True)
            elites = pool[:N_ELITE]
            med = float(np.median([b for b, _, _ in scored])) if scored else float('nan')
            history.append({'gen': gen, 'best': elites[0][0], 'median': med, 'goal': goal,
                            'best_pnl': elites[0][2].get('pnl'),
                            'best_kind': elites[0][1]['kind'], 'best_inputs': len(elites[0][2]['inputs'])})
            send(('gen', history[-1]))

    send(('info', 'Testing the champion once on the final test bars...'))
    champ_b, champ_g, champ_r = elites[0]
    fit_all = pd.concat([train, val])
    test_res = evaluate(champ_g, feats, target, fit_all, test)
    no_news_mask = [m and f not in NEWS_FEATS for f, m in zip(feats, champ_g['mask'])]
    test_no_news = None
    if any(no_news_mask) and no_news_mask != champ_g['mask']:
        test_no_news = evaluate(dict(champ_g, mask=no_news_mask), feats, target, fit_all, test)
    result = {
        'target': target, 'goal': goal, 'timeframe': tf, 'memory_key': key, 'horizon': horizon,
        'generations': n_gens, 'models_per_generation': n_per_gen, 'variation': variation,
        'kinds': list(kinds), 'neural_network': {'neurons': list(nn['h']), 'layers': nn['layers']},
        'inputs_allowed': feats, 'history': history,
        'champion': {k: v for k, v in champ_g.items() if k != 'mask'} | {'inputs': champ_r['inputs']},
        'validation': champ_r, 'test': test_res, 'test_without_news': test_no_news,
        'baselines_test': baselines(fit_all, test, target, horizon),
        'test_period': f'{test.index[0].date()} to {test.index[-1].date()}',
        'minutes': round((time.time() - t0) / 60, 1),
        'started_from_memory': len(seeds),
        'elites': pack_elites(elites, feats),
    }
    if not report:
        return result
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(RESULTS_DIR, f'{stamp}_{key}.json')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(result, fh, indent=2, default=str)
    result['saved_to'] = path
    send(('done', result))


CHECK_SHARE = 0.10   # "Train until profitable" keeps the newest 10% of the bars aside as the check period
WF_PERIOD = {'5m': ('W', 'week'), '1h': ('M', 'month')}   # walk-forward: one test per week / per month
WF_TEST_SHARE = 0.5   # the tests cover the newest half of the bars; the first test learns on the older half


def walk_windows(index, tf):
    """(start, end) positions of each test period: whole calendar weeks (5-minute) or months (hourly),
    covering the newest half of the bars."""
    code = WF_PERIOD[tf][0]
    per = index.tz_localize(None).to_period(code)
    starts = [0] + [i for i in range(1, len(per)) if per[i] != per[i - 1]] + [len(per)]
    first = int((1 - WF_TEST_SHARE) * len(index))
    wins = [(a, b) for a, b in zip(starts[:-1], starts[1:]) if a >= first]
    if len(wins) > 1 and wins[-1][1] - wins[-1][0] < 0.4 * (wins[-2][1] - wins[-2][0]):
        wins = wins[:-1]           # the newest period has only just started: too few bars to test on
    return wins


def run_walk_forward(data, tf, target, feats, n_gens, n_per_gen, send, stop, goal, variation, kinds, nn,
                     horizon='3h'):
    """For each test period: a fresh AI search that only sees the bars BEFORE the period, then its champion
    trades the period once. Like using the lab for real, one period after the other."""
    gap = horizon_bars(horizon, tf)
    wins = walk_windows(data.index, tf)
    word = WF_PERIOD[tf][1]
    t0 = time.time()
    rows = []
    for k, (lo, hi) in enumerate(wins, 1):
        past, period = data.iloc[:lo - gap], data.iloc[lo:hi]
        span = f'{period.index[0]:%Y-%m-%d} to {period.index[-1]:%Y-%m-%d}'
        send(('wf_window', k, len(wins), span, word))
        r = run_search(past, tf, target, feats, n_gens, n_per_gen, send, stop, (), goal, variation, kinds, nn,
                       report=False, holdout=period, horizon=horizon)
        if r is None:
            send(('wf_stopped', rows))
            return
        hold = r['baselines_test'].get('Always UP (buy and hold)', {})
        test = r['test'] or {}
        rows.append({'n': k, 'span': span, 'bars': len(period), 'learn_bars': len(past),
                     'ai': test.get('pnl', float('nan')), 'hold': hold.get('pnl', float('nan')),
                     'trades': test.get('trades', 0), 'bacc': test.get('bacc', float('nan')),
                     'kind': r['champion']['kind'], 'end': str(period.index[-1])})
        send(('wf_window_done', rows[-1]))
    key = mem_key(target, goal, tf, horizon)
    summary = {'target': target, 'goal': goal, 'timeframe': tf, 'horizon': horizon, 'period_word': word, 'rows': rows,
               'generations': n_gens, 'models_per_generation': n_per_gen, 'variation': variation,
               'kinds': list(kinds), 'minutes': round((time.time() - t0) / 60, 1)}
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(RESULTS_DIR, f'{stamp}_walk_forward_{key}.json')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2, default=str)
    summary['saved_to'] = path
    send(('wf_done', summary))


def run_until_profitable(data, tf, target, feats, n_gens, n_per_gen, send, stop, goal, variation, kinds, nn,
                         max_tries, profit_target=0.0, horizon='3h', seeds=()):
    """Runs one after the other until a champion makes at least profit_target (0.05 = +5%) in the
    final test, after costs. profit_target 0 means any profit.
    The first try starts from the saved best models (seeds). Each try then saves its best models, and the
    next try starts from them, so nothing found is lost.
    The newest bars (the check period) are never used by any try: the winner is tested on them once,
    at the very end, to see whether its final-test profit was real or luck."""
    gap = horizon_bars(horizon, tf)
    i_check = int((1 - CHECK_SHARE) * len(data))
    main, check = data.iloc[:i_check - gap], data.iloc[i_check:]
    check_txt = f'{check.index[0]:%Y-%m-%d} to {check.index[-1]:%Y-%m-%d}'
    t0 = time.time()
    tries, winner = [], None
    seeds = list(seeds)
    for k in range(1, max_tries + 1):
        send(('try', k, max_tries, check_txt))
        r = run_search(main, tf, target, feats, n_gens, n_per_gen, send, stop, seeds, goal, variation, kinds, nn,
                       report=False, horizon=horizon)
        if r is None:
            send(('until_stopped', tries))
            return
        # Save this try's best models (the window writes them to the saved-models file), and continue from them.
        send(('until_saved', r['memory_key'], r['elites'], n_gens, k == 1 and not seeds))
        started_from = len(seeds)
        seeds = unpack_saved(r['elites'], feats)
        test = r['test'] or {}
        pnl = test.get('pnl', float('nan'))
        tries.append({'try': k, 'test_pnl': pnl, 'test_steady': test.get('steady', float('nan')),
                      'kind': r['champion']['kind'], 'test_period': r['test_period'],
                      'started_from': started_from, 'saved': len(r['elites'])})
        send(('try_done', tries[-1]))
        if (pnl > 0) if profit_target <= 0 else (pnl >= profit_target):
            winner = r
            break
    key = mem_key(target, goal, tf, horizon)
    summary = {'target': target, 'goal': goal, 'timeframe': tf, 'horizon': horizon, 'max_tries': max_tries,
               'tries': tries,
               'profit_target': profit_target,
               'check_period': check_txt, 'check_bars': len(check),
               'check_days': (check.index[-1] - check.index[0]).days, 'minutes': round((time.time() - t0) / 60, 1)}
    if winner is not None:
        send(('info', 'A try reached the profit target in the final test. Testing it once on the check period...'))
        g, f = saved_to_full_genome(winner['champion'])
        fit = main.assign(y=main[f'y_{target}'])
        chk = check.assign(y=check[f'y_{target}'])
        summary['check'] = evaluate(g, f, target, fit, chk)
        summary['check_baselines'] = baselines(fit, chk, target, horizon)
        summary['winner'] = winner
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(RESULTS_DIR, f'{stamp}_until_profitable_{key}.json')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(summary, fh, indent=2, default=str)
    summary['saved_to'] = path
    if winner is not None:
        winner['saved_to'] = path
    send(('until_done', summary))


def saved_to_full_genome(s):
    feats = list(s['inputs'])
    g = {k: v for k, v in s.items() if k not in ('inputs', 'selection_score', 'saved')}
    g['mask'] = [True] * len(feats)
    return g, feats


def compare_models(data, tf, target, mem_entry, goal='score', horizon='3h'):
    mk = metric_of(goal)
    d = data.assign(y=data[f'y_{target}'])
    train, val, test = split(d, horizon_bars(horizon, tf))
    fit_all = pd.concat([train, val])
    out = {'target': target, 'goal': goal, 'timeframe': tf, 'horizon': horizon,
           'test_period': f'{test.index[0].date()} to {test.index[-1].date()}',
           'runs': mem_entry.get('runs'), 'generations': mem_entry.get('generations'), 'models': {}}
    for name, s in [('First', mem_entry['original']), ('Latest', mem_entry['models'][0])]:
        g, feats = saved_to_full_genome(s)
        out['models'][name] = {'kind': g['kind'], 'inputs': feats, 'saved': s.get('saved', mem_entry.get('updated')),
                               'val': evaluate(g, feats, target, train, val),
                               'test': evaluate(g, feats, target, fit_all, test)}
    bv, bt = baselines(train, val, target, horizon), baselines(fit_all, test, target, horizon)
    best = max(bv, key=lambda k: bv[k][mk])   # the rule is chosen on the choosing period, not on the test
    out['models']['Best simple rule'] = {'kind': best, 'inputs': [], 'saved': '', 'val': bv[best], 'test': bt[best]}
    return out


# ================================================================ SIMPLE RULE (buy the dip, same method as the SPY bot)
def wilder_rsi(close, period=2):
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    out = 100 - 100 / (1 + avg_gain / avg_loss)
    return out.where(avg_loss != 0, 100.0)


def rule_arrays(df, grid, trend_len):
    c = df['Close']
    arr = {'open': df['Open'].values, 'close': c.values, 'trend': c.rolling(trend_len).mean().values,
           'rsi2': wilder_rsi(c, 2).values, 'index': df.index}
    for n in grid['exit_ma']:
        arr[f'sma{n}'] = c.rolling(n).mean().values
    return arr


def rule_backtest(a, entry_rsi, exit_ma, max_bars, cost):
    """Walks bar by bar. Decides at each bar's CLOSE, trades at the NEXT bar's OPEN."""
    o, c, trend, rsi2, ex = a['open'], a['close'], a['trend'], a['rsi2'], a[f'sma{exit_ma}']
    n = len(c)
    ret = np.zeros(n)
    inpos = np.zeros(n, dtype=bool)
    trades = []
    holding, order = False, None
    entry_price, entry_i, held = 0.0, 0, 0
    for i in range(n):
        if order == 'buy':
            entry_price = o[i] * (1 + cost)
            entry_i, held, holding = i, 0, True
            ret[i] = c[i] / entry_price - 1
        elif order == 'sell':
            exit_price = o[i] * (1 - cost)
            ret[i] = exit_price / c[i - 1] - 1
            trades.append((entry_i, i, exit_price / entry_price - 1, held, False))
            holding = False
        elif holding:
            ret[i] = c[i] / c[i - 1] - 1
        order = None
        if holding:
            held += 1
            inpos[i] = True
            if c[i] > ex[i] or held >= max_bars:
                order = 'sell'
        elif not np.isnan(trend[i]) and not np.isnan(rsi2[i]) and c[i] > trend[i] and rsi2[i] < entry_rsi:
            order = 'buy'
    if holding:
        trades.append((entry_i, n - 1, c[-1] / entry_price - 1, held, True))
    return ret, inpos, trades, order


def rule_score(ret, inpos, trades, lo, hi, bars_per_year):
    r = ret[lo:hi]
    eq = np.cumprod(1 + r)
    peak = np.maximum.accumulate(eq)
    t = [x for x in trades if lo <= x[0] < hi]
    sd = r.std()
    return {
        'total': float(eq[-1] - 1),
        'sharpe': float(r.mean() / sd * np.sqrt(bars_per_year)) if sd > 0 else 0.0,
        'maxdd': float((eq / peak - 1).min()),
        'trades': len(t),
        'win': float(np.mean([x[2] > 0 for x in t])) if t else float('nan'),
        'avg': float(np.mean([x[2] for x in t])) if t else float('nan'),
        'inmkt': float(inpos[lo:hi].mean()),
        'equity': eq,
    }


def buy_hold(a, lo, hi, cost):
    o, c = a['open'], a['close']
    r = np.zeros(len(c))
    r[lo] = c[lo] / (o[lo] * (1 + cost)) - 1
    r[lo + 1:hi] = c[lo + 1:hi] / c[lo:hi - 1] - 1
    inpos = np.zeros(len(c), dtype=bool)
    inpos[lo:hi] = True
    total = c[hi - 1] / (o[lo] * (1 + cost)) - 1
    return r, inpos, [(lo, hi - 1, total, hi - lo, True)]


def rule_signal(a, params, cost, tf):
    """What the rule says on the newest finished bar."""
    _, inpos, trades, order = rule_backtest(a, **params, cost=cost)
    i = len(a['close']) - 1
    out = {'tf': tf, 'time': a['index'][i], 'close': float(a['close'][i]), 'trend': float(a['trend'][i]),
           'rsi2': float(a['rsi2'][i]), 'params': params, 'order': order, 'in_trade': bool(inpos[i])}
    if inpos[i] and trades and trades[-1][4]:
        e = trades[-1]
        out.update(entry_time=a['index'][e[0]], held=e[3], open_return=e[2])
    return out


def run_rule_study(df, tf, grid, trend_len, cost, send):
    a = rule_arrays(df, grid, trend_len)
    n = len(df)
    years = max((df.index[-1] - df.index[0]).days / 365.25, 1 / 365.25)
    bpy = n / years
    i1, i2 = int(0.70 * n), int(0.85 * n)
    periods = {'learn': (0, i1), 'choose': (i1, i2), 'test': (i2, n)}
    keys = list(grid)
    combos = [dict(zip(keys, v)) for v in product(*grid.values())]
    learn = []
    for p in combos:
        ret, inpos, trades, _ = rule_backtest(a, **p, cost=cost)
        learn.append((p, rule_score(ret, inpos, trades, *periods['learn'], bpy)))
    learn.sort(key=lambda x: x[1]['sharpe'], reverse=True)
    top = learn[:RULE_TOP]
    choose = []
    for p, _ in top:
        ret, inpos, trades, _ = rule_backtest(a, **p, cost=cost)
        choose.append((p, rule_score(ret, inpos, trades, *periods['choose'], bpy)))
    chosen = max(choose, key=lambda x: x[1]['sharpe'])[0]
    ret, inpos, trades, _ = rule_backtest(a, **chosen, cost=cost)
    test = rule_score(ret, inpos, trades, *periods['test'], bpy)
    bh = rule_score(*buy_hold(a, *periods['test'], cost), *periods['test'], bpy)
    idx = df.index
    fmt = '%Y-%m-%d' if tf == '1d' else '%Y-%m-%d %H:%M'
    span = {k: f'{idx[lo]:{fmt}} to {idx[hi - 1]:{fmt}}' for k, (lo, hi) in periods.items()}
    result = {'tf': tf, 'grid': grid, 'trend_len': trend_len, 'cost': cost, 'n_combos': len(combos),
              'learn_top': top, 'choose': choose, 'chosen': chosen, 'test': test, 'buy_hold': bh,
              'spans': span, 'test_index': idx[i2:n], 'signal': rule_signal(a, chosen, cost, tf)}
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = os.path.join(RESULTS_DIR, f'{stamp}_rule_{tf}.json')
    strip = lambda s: {k: v for k, v in s.items() if k != 'equity'}
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump({'timeframe': tf, 'grid': grid, 'trend_len': trend_len, 'cost': cost, 'spans': span,
                   'learn_top': [(p, strip(s)) for p, s in top], 'choose': [(p, strip(s)) for p, s in choose],
                   'chosen': chosen, 'test': strip(test), 'buy_hold': strip(bh)}, fh, indent=2, default=str)
    result['saved_to'] = path
    send(('rule_done', result))


def rule_label(p):
    return f'RSI<{p["entry_rsi"]:<2} sell>avg{p["exit_ma"]:<2} max {p["max_bars"]:>2} bars'


# ================================================================ alerts: the rule the lab keeps watching
def load_watch():
    try:
        with open(WATCH_FILE, encoding='utf-8') as fh:
            w = json.load(fh)
        return w if w.get('tf') in TIMEFRAMES and w.get('params') else None
    except (OSError, ValueError):
        return None


def save_watch(w):
    os.makedirs(os.path.dirname(WATCH_FILE), exist_ok=True)
    with open(WATCH_FILE + '.tmp', 'w', encoding='utf-8') as fh:
        json.dump(w, fh, indent=2)
    os.replace(WATCH_FILE + '.tmp', WATCH_FILE)


def watch_signal(df, w):
    a = rule_arrays(df, {'exit_ma': [w['params']['exit_ma']]}, w['trend_len'])
    return rule_signal(a, w['params'], w['cost'], w['tf'])


def paper_start_of(w):
    """When paper trading of the watched rule started (New York time)."""
    t = w.get('paper_start') or w.get('set')
    ts = pd.Timestamp(t)
    return ts.tz_localize(NY) if ts.tzinfo is None else ts.tz_convert(NY)


def paper_trading(df, w):
    """What the watched rule would have done since paper trading started, with its settings frozen at the
    start: only bars after the start count, so it is a true test on new prices. None if no bar yet."""
    start = paper_start_of(w)
    a = rule_arrays(df, {'exit_ma': [w['params']['exit_ma']]}, w['trend_len'])
    ret, inpos, trades, _ = rule_backtest(a, **w['params'], cost=w['cost'])
    idx = df.index
    first = int(idx.searchsorted(start))
    if first >= len(idx):
        return None
    ret = ret.copy()
    for e, x, *_ in trades:
        if e < first:                       # a trade already running at the start does not count
            ret[e:x + 1] = 0
    mine = [t for t in trades if t[0] >= first]
    r = ret[first:]
    eq = np.cumprod(1 + r)
    o, c = a['open'], a['close']
    hold_eq = c[first:] / o[first] - 1
    closed = [t for t in mine if not t[4]]
    days = np.diff(idx[first:].asi8) / 86_400e9 if len(idx) - first > 1 else np.array([])
    gaps = [(idx[first + i], idx[first + i + 1]) for i in np.where(days > 4)[0]]
    return {
        'start': start, 'first_bar': idx[first], 'last_bar': idx[-1], 'bars': len(r),
        'index': idx[first:], 'equity': eq - 1, 'hold': hold_eq,
        'total': float(eq[-1] - 1), 'hold_total': float(hold_eq[-1]),
        'maxdd': float((eq / np.maximum.accumulate(eq) - 1).min()),
        'trades': [{'buy_time': idx[e], 'buy_price': float(o[e]), 'sell_time': None if op else idx[x],
                    'sell_price': None if op else float(o[x]), 'bars': h, 'result': float(res), 'open': bool(op)}
                   for e, x, res, h, op in mine],
        'n_closed': len(closed), 'wins': sum(t[2] > 0 for t in closed),
        'avg': float(np.mean([t[2] for t in closed])) if closed else float('nan'),
        'gaps': gaps,
    }


def play_alert_sound():
    try:
        import winsound
        for _ in range(3):
            winsound.PlaySound('SystemExclamation', winsound.SND_ALIAS)
    except Exception:
        pass


# ================================================================ the window
class SpyTradingLab(tk.Tk):
    def __init__(self, selftest=None):
        super().__init__()
        self.title('SPY Trading Lab')
        self.geometry('1280x990+0+0')
        self.minsize(1100, 860)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.prices, self.built, self.full_loaded = {}, {}, set()
        self.worker = None
        self.live_workers = {}
        self.selftest = selftest
        self.history = []
        self.seed_note = ''
        self.last_result = None
        self.until_try = None
        self.error_text = ''
        self.compare_win = None
        self.last_compare = None
        self.rule_result = None
        self.rule_signal = None
        self.watch = load_watch()
        self.alert_win = None
        self.live_job = None
        self._build()
        if selftest:
            self._selftest_settings()
        self.after(100, self._poll)
        self.after(300, lambda: self._refresh_prices(first=True))
        if selftest:
            self.after(500, self._start_selftest)

    # ------------------------------------------------------------ number formatting
    def p(self, v, sign=False):
        if v is None or v != v:
            return '-'
        d = self._decimals()
        return f'{v:+.{d}%}' if sign else f'{v:.{d}%}'

    def _decimals(self):
        try:
            return min(5, max(1, int(self.decimals.get())))
        except (tk.TclError, ValueError):
            return 1

    def tf(self):
        return self.timeframe.get()

    # ------------------------------------------------------------ layout
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use('vista')
        except tk.TclError:
            pass
        style.configure('Head.TLabel', font=('Segoe UI', 11, 'bold'))
        style.configure('Big.TButton', font=('Segoe UI', 11, 'bold'), padding=6)
        style.configure('Live.TLabel', font=('Segoe UI', 11, 'bold'), foreground='#1e7b34')

        # ---- top bar: price data, live price, decimals (shared by both tabs)
        top = ttk.LabelFrame(self, text='SPY price data (Yahoo Finance, regular market hours)', padding=(8, 2))
        top.pack(fill='x', padx=10, pady=(8, 0))
        r1 = ttk.Frame(top)
        r1.pack(fill='x')
        self.timeframe = tk.StringVar(value='5m')
        for key, cfg in TIMEFRAMES.items():
            ttk.Radiobutton(r1, text=cfg['label'], value=key, variable=self.timeframe,
                            command=self._on_tf_change).pack(side='left', padx=(0, 10))
        self.history_len = tk.StringVar(value='All')
        hl = ttk.Combobox(r1, textvariable=self.history_len, values=list(HISTORY), width=9, state='readonly')
        hl.pack(side='right')
        hl.bind('<<ComboboxSelected>>', lambda _: self._on_history_change())
        ttk.Label(r1, text='Use the last:').pack(side='right', padx=4)
        r2 = ttk.Frame(top)
        r2.pack(fill='x', pady=(2, 0))
        self.live_label = ttk.Label(r2, text='Latest price: loading...', style='Live.TLabel')
        self.live_label.pack(side='left', padx=(0, 16))
        self.auto_refresh = tk.BooleanVar(value=True)
        ttk.Checkbutton(r2, text='Refresh every 5 minutes', variable=self.auto_refresh,
                        command=self._schedule_live).pack(side='left')
        self.refresh_btn = ttk.Button(r2, text='Refresh now', command=self._refresh_prices)
        self.refresh_btn.pack(side='left', padx=8)
        self.decimals = tk.IntVar(value=1)
        ttk.Spinbox(r2, from_=1, to=5, textvariable=self.decimals, width=4,
                    command=self._on_decimals_change).pack(side='right')
        ttk.Label(r2, text='Decimals in %:').pack(side='right', padx=4)
        self.decimals.trace_add('write', lambda *_: self._on_decimals_change())
        self.data_label = ttk.Label(top, text='Loading prices...', foreground='#555', wraplength=1220,
                                    justify='left')
        self.data_label.pack(anchor='w')

        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill='both', expand=True, padx=6, pady=6)
        ai = ttk.Frame(self.tabs)
        rule = ttk.Frame(self.tabs)
        self.tabs.add(ai, text='  AI models (evolution)  ')
        self.tabs.add(rule, text='  Simple rule (buy the dip)  ')
        self._build_ai_tab(ai)
        self._build_rule_tab(rule)
        self._update_note()
        self._sync_goal()
        self._refresh_memory_label()

    def _text_box(self, parent, height):
        tf = ttk.Frame(parent)
        tf.pack(fill='both', expand=True)
        t = tk.Text(tf, wrap='word', font=('Consolas', 10), height=height, relief='solid', borderwidth=1)
        sb = ttk.Scrollbar(tf, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        t.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        t.tag_configure('h', font=('Consolas', 10, 'bold'))
        t.tag_configure('big', font=('Segoe UI', 12, 'bold'))
        t.tag_configure('good', foreground='#1e7b34')
        t.tag_configure('bad', foreground='#b3261e')
        t.tag_configure('warn', foreground='#9a6700')
        return t

    def _chart(self, parent, h):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        fig = Figure(figsize=(7, h), dpi=100)
        ax = fig.add_subplot(111)
        canvas = FigureCanvasTkAgg(fig, master=parent)
        canvas.get_tk_widget().pack(fill='x')
        return fig, ax, canvas

    def _build_ai_tab(self, tab):
        left = ttk.Frame(tab, padding=8)
        left.pack(side='left', fill='y')
        right = ttk.Frame(tab, padding=8)
        right.pack(side='left', fill='both', expand=True)

        ttk.Label(left, text='1. What to predict', style='Head.TLabel').pack(anchor='w')
        self.target = tk.StringVar(value='updown')
        self.horizon = tk.StringVar(value='3h')
        pr = ttk.Frame(left)
        pr.pack(anchor='w', padx=8, pady=(2, 0))
        self.target_box = ttk.Combobox(pr, values=list(TARGETS.values()), state='readonly', width=21)
        self.target_box.pack(side='left')
        self.target_box.bind('<<ComboboxSelected>>', lambda _: self._on_target_pick())
        ttk.Label(pr, text='Time ahead:').pack(side='left', padx=(10, 4))
        self.horizon_box = ttk.Combobox(pr, values=[v[0] for v in HORIZONS.values()], state='readonly', width=9)
        self.horizon_box.pack(side='left')
        self.horizon_box.bind('<<ComboboxSelected>>', lambda _: self._on_horizon_pick())
        self.horizon_note = ttk.Label(left, text='', foreground='#555')
        self.horizon_note.pack(anchor='w', padx=8)
        self._show_prediction_choice()
        gl = ttk.Frame(left)
        gl.pack(anchor='w', padx=8, pady=(4, 0))
        ttk.Label(gl, text='Goal:', font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, sticky='w')
        self.goal = tk.StringVar(value='steady')
        self.goal_btns = {}
        for i, (key, label) in enumerate(GOALS.items()):
            b = ttk.Radiobutton(gl, text=label, value=key, variable=self.goal, command=self._on_goal_change)
            b.grid(row=i // 2, column=1 + i % 2, sticky='w', padx=(6, 0))
            self.goal_btns[key] = b

        ttk.Label(left, text='2. Size of the run', style='Head.TLabel').pack(anchor='w', pady=(8, 0))
        row = ttk.Frame(left)
        row.pack(anchor='w', padx=8, pady=2)
        ttk.Label(row, text='Generations:').grid(row=0, column=0, sticky='w')
        self.n_gens = tk.IntVar(value=15)
        ttk.Spinbox(row, from_=1, to=100, textvariable=self.n_gens, width=7).grid(row=0, column=1, padx=6)
        ttk.Label(row, text='Models per generation:').grid(row=0, column=2, sticky='w', padx=(8, 0))
        self.n_models = tk.IntVar(value=1000)
        ttk.Spinbox(row, from_=10, to=5000, increment=100, textvariable=self.n_models, width=7).grid(row=0, column=3, padx=6)
        ttk.Label(row, text='Different from best (%):').grid(row=1, column=0, sticky='w', pady=(4, 0))
        self.variation = tk.IntVar(value=DEFAULT_VARIATION)
        ttk.Spinbox(row, from_=1, to=100, increment=5, textvariable=self.variation, width=7).grid(
            row=1, column=1, padx=6, pady=(4, 0))
        self.variation_note = ttk.Label(row, text='', foreground='#555')
        self.variation_note.grid(row=1, column=2, columnspan=2, sticky='w', padx=(8, 0), pady=(4, 0))
        self.variation.trace_add('write', lambda *_: self._update_variation_note())
        kr = ttk.Frame(left)
        kr.pack(anchor='w', padx=8, pady=(1, 0))
        ttk.Label(kr, text='Kinds of model:').pack(side='left')
        self.kind_vars = {}
        for k in ALL_KINDS:
            var = tk.BooleanVar(value=True)
            ttk.Checkbutton(kr, text=KIND_NAME[k], variable=var, command=self._update_note).pack(side='left', padx=(6, 0))
            self.kind_vars[k] = var
        nr = ttk.Frame(left)
        nr.pack(anchor='w', padx=8, pady=(1, 0))
        ttk.Label(nr, text='Neural network: neurons from').pack(side='left')
        self.nn_lo = tk.IntVar(value=DEFAULT_NN['h'][0])
        self.nn_hi = tk.IntVar(value=DEFAULT_NN['h'][1])
        self.nn_layers = tk.IntVar(value=DEFAULT_NN['layers'])
        self.nn_widgets = []
        for var, text, top in ((self.nn_lo, 'to', MAX_NEURONS), (self.nn_hi, 'layers', MAX_NEURONS),
                               (self.nn_layers, None, MAX_LAYERS)):
            sp = ttk.Spinbox(nr, from_=1, to=top, textvariable=var, width=4)
            sp.pack(side='left', padx=(4, 0))
            self.nn_widgets.append(sp)
            var.trace_add('write', lambda *_: self._update_note())
            if text:
                ttk.Label(nr, text=text).pack(side='left', padx=(4, 0))
        self.nn_note = ttk.Label(nr, text='', foreground='#555')
        self.nn_note.pack(side='left', padx=(6, 0))
        self.n_gens.trace_add('write', lambda *_: self._update_note())
        self.n_models.trace_add('write', lambda *_: self._update_note())

        head = ttk.Frame(left)
        head.pack(anchor='w', fill='x', pady=(6, 0))
        ttk.Label(head, text='3. Inputs the AI may use', style='Head.TLabel').pack(side='left')
        ttk.Button(head, text='None', width=6, command=lambda: self._set_all(False)).pack(side='right')
        ttk.Button(head, text='All', width=5, command=lambda: self._set_all(True)).pack(side='right', padx=4)
        self.checks = {}
        box = ttk.Frame(left)
        box.pack(anchor='w', fill='x')
        cols = [ttk.Frame(box), ttk.Frame(box)]
        cols[0].grid(row=0, column=0, sticky='n')
        cols[1].grid(row=0, column=1, sticky='n', padx=(10, 0))
        place = {'Price change': 0, 'Volume': 0, 'Time and calendar': 0}
        for group, items in INPUT_GROUPS.items():
            lf = ttk.LabelFrame(cols[place.get(group, 1)], text=group, padding=(6, 0))
            lf.pack(anchor='w', fill='x', pady=1)
            for key, label in items:
                var = tk.BooleanVar(value=True)
                ttk.Checkbutton(lf, text=label, variable=var, command=self._update_note).pack(anchor='w')
                self.checks[key] = var

        btns = ttk.Frame(left)
        btns.pack(anchor='w', fill='x', pady=(6, 0))
        self.start_btn = ttk.Button(btns, text='Start', style='Big.TButton', command=self._start)
        self.start_btn.pack(side='left')
        self.until_btn = ttk.Button(btns, text='Until X% profit', command=self._start_until)
        self.until_btn.pack(side='left', padx=(6, 0))
        self.wf_btn = ttk.Button(btns, text='Walk-forward test', command=self._start_walk_forward)
        self.wf_btn.pack(side='left', padx=(6, 0))
        self.stop_btn = ttk.Button(btns, text='Stop', command=self._stop, state='disabled')
        self.stop_btn.pack(side='left', padx=8)
        self.size_note = ttk.Label(left, text='', foreground='#555')
        self.size_note.pack(anchor='w', padx=2)

        mem = ttk.LabelFrame(left, text='Saved best models (saved automatically after each run)', padding=(6, 3))
        mem.pack(anchor='w', fill='x', pady=(6, 0))
        self.mem_label = ttk.Label(mem, text='', wraplength=440, justify='left')
        self.mem_label.pack(anchor='w')
        mb = ttk.Frame(mem)
        mb.pack(anchor='w', pady=(6, 0))
        self.compare_btn = ttk.Button(mb, text='Compare first vs latest', command=self._compare)
        self.compare_btn.pack(side='left')
        self.reset_btn = ttk.Button(mb, text='Forget saved models (start fresh)', command=self._reset_memory)
        self.reset_btn.pack(side='left', padx=8)

        ttk.Label(right, text='Progress', style='Head.TLabel').pack(anchor='w')
        self.gen_label = ttk.Label(right, text='Generations: 0 of 0')
        self.gen_label.pack(anchor='w')
        self.gen_bar = ttk.Progressbar(right, maximum=1, length=600)
        self.gen_bar.pack(fill='x', pady=(0, 6))
        self.model_label = ttk.Label(right, text='Models in this generation: 0 of 0')
        self.model_label.pack(anchor='w')
        self.model_bar = ttk.Progressbar(right, maximum=1, length=600)
        self.model_bar.pack(fill='x')
        self.status = ttk.Label(right, text='Ready. Choose your settings and press Start.', foreground='#1a5fb4',
                                wraplength=760, justify='left')
        self.status.pack(anchor='w', pady=(6, 4))
        self.fig, self.ax, self.canvas = self._chart(right, 2.8)
        self._draw_chart()
        ttk.Label(right, text='Results', style='Head.TLabel').pack(anchor='w', pady=(8, 0))
        self.out = self._text_box(right, 12)

    def _build_rule_tab(self, tab):
        left = ttk.Frame(tab, padding=8)
        left.pack(side='left', fill='y')
        right = ttk.Frame(tab, padding=8)
        right.pack(side='left', fill='both', expand=True)

        ttk.Label(left, text='The rule (long only)', style='Head.TLabel').pack(anchor='w')
        ttk.Label(left, wraplength=420, justify='left', text=(
            'BUY when the price is above its long average (uptrend) AND the 2-bar RSI is very low (a short dip).\n'
            'SELL when the price closes above a short average (it bounced), or after a maximum number of bars.\n'
            'Decided at the close of each bar, traded at the open of the NEXT bar.')).pack(anchor='w', pady=(2, 8))

        ttk.Label(left, text='Settings to try (separate with commas)', style='Head.TLabel').pack(anchor='w')
        form = ttk.Frame(left)
        form.pack(anchor='w', pady=4)
        self.rule_vars = {}
        rows = [('entry_rsi', 'Buy when RSI(2) is below:', RULE_GRID['entry_rsi']),
                ('exit_ma', 'Sell above the average of (bars):', RULE_GRID['exit_ma']),
                ('max_bars', 'Or sell after at most (bars):', RULE_GRID['max_bars']),
                ('trend', 'Uptrend = above the average of (bars):', [RULE_TREND]),
                ('cost', 'Cost per buy and per sell (%):', [COST * 100])]
        for i, (key, label, default) in enumerate(rows):
            ttk.Label(form, text=label).grid(row=i, column=0, sticky='w', pady=2)
            var = tk.StringVar(value=', '.join(f'{x:g}' for x in default))
            ttk.Entry(form, textvariable=var, width=16).grid(row=i, column=1, padx=6, sticky='w')
            self.rule_vars[key] = var
        self.rule_note = ttk.Label(left, text='', foreground='#555', wraplength=420, justify='left')
        self.rule_note.pack(anchor='w')
        self.rule_btn = ttk.Button(left, text='Run learn / choose / final test', style='Big.TButton',
                                   command=self._run_rule)
        self.rule_btn.pack(anchor='w', pady=(8, 10))

        sig = ttk.LabelFrame(left, text='Signal right now (newest finished bar)', padding=8)
        sig.pack(anchor='w', fill='x')
        self.signal_text = tk.Text(sig, wrap='word', font=('Segoe UI', 10), height=8, width=52,
                                   relief='flat', background=self.cget('background'))
        self.signal_text.pack(fill='x')
        self.signal_text.tag_configure('big', font=('Segoe UI', 12, 'bold'))
        self.signal_text.tag_configure('good', foreground='#1e7b34')
        self.signal_text.tag_configure('bad', foreground='#b3261e')
        self.alerts_on = tk.BooleanVar(value=(self.watch or {}).get('alerts_on', True))
        ttk.Checkbutton(sig, text='Alert me on BUY and SELL (sound + pop-up window)', variable=self.alerts_on,
                        command=self._on_alerts_toggle).pack(anchor='w', pady=(4, 0))
        self.watch_label = ttk.Label(sig, text='', foreground='#555', wraplength=400, justify='left')
        self.watch_label.pack(anchor='w')
        pr = ttk.Frame(sig)
        pr.pack(anchor='w', fill='x', pady=(4, 0))
        self.paper_btn = ttk.Button(pr, text='Paper trading log', command=self._open_paper)
        self.paper_btn.pack(side='left')
        self.paper_label = ttk.Label(pr, text='', wraplength=290, justify='left')
        self.paper_label.pack(side='left', padx=(8, 0))
        self.paper_win = None
        self._show_signal()
        self._show_watch()

        ttk.Label(right, text='Final test: rule vs buy and hold', style='Head.TLabel').pack(anchor='w')
        self.rfig, self.rax, self.rcanvas = self._chart(right, 3.2)
        self._draw_rule_chart()
        ttk.Label(right, text='Results', style='Head.TLabel').pack(anchor='w', pady=(8, 0))
        self.rule_out = self._text_box(right, 16)
        self.rule_out.insert('end', 'Press "Run learn / choose / final test" to try every combination of the settings.\n')

    # ------------------------------------------------------------ small helpers
    def _set_all(self, value):
        for v in self.checks.values():
            v.set(value)
        self._update_note()

    def _update_note(self):
        if hasattr(self, 'variation_note'):
            self._update_variation_note()
        try:
            total = int(self.n_gens.get()) * int(self.n_models.get())
        except (tk.TclError, ValueError):
            return
        n_in = sum(v.get() for v in self.checks.values()) if hasattr(self, 'checks') else 0
        if not TIMEFRAMES[self.tf()]['ai']:
            self.size_note.configure(text='The AI needs 5-minute or hourly bars.', foreground='#b3261e')
            return
        # About 0.5 min per 1,000 models on 13,000 bars, growing with the number of bars.
        df = self.prices.get(self.tf()) if hasattr(self, 'prices') else None
        n_bars = 13000
        if df is not None:
            days = HISTORY.get(self.history_len.get())
            n_bars = len(df) if not days else int((df.index >= df.index[-1] - pd.Timedelta(days=days)).sum())
        # The kinds of model matter most: a neural network is about 40 times slower than a simple formula.
        kinds = self._kinds() if hasattr(self, 'kind_vars') else list(ALL_KINDS)
        if not kinds:
            self.size_note.configure(text='Tick at least one kind of model.', foreground='#b3261e')
            return
        nn = self._nn()
        if nn is None:
            self.size_note.configure(text='Check the neural network size.', foreground='#b3261e')
            return
        # A bigger neural network takes longer: scaled by its number of parameters vs the usual size.
        n_cls = 3 if self.target.get() == 'dir' else 2
        mid = (nn['h'][0] + nn['h'][1]) / 2
        nn_scale = nn_parameters(26, mid, nn['layers'], n_cls) / nn_parameters(26, 34, 1, n_cls)
        sec = dict(KIND_SECONDS, mlp=KIND_SECONDS['mlp'] * max(0.3, nn_scale))
        speed = np.mean([sec[k] for k in kinds]) / np.mean(list(KIND_SECONDS.values()))
        mins = total / 1000 * 0.5 * max(n_bars, 2000) / 13000 * speed
        self.est_minutes = mins
        when = f'{mins / 60:.1f} hours' if mins >= 90 else f'{max(1, round(mins))} min'
        self.size_note.configure(text=f'{total:,} models | {n_bars:,} bars | about {when}', foreground='#555')

    def _kinds(self):
        return [k for k in ALL_KINDS if self.kind_vars[k].get()]

    def _nn(self):
        """The chosen neural network size, or None if the numbers do not make sense.
        Also writes how many parameters that means under the boxes."""
        if not hasattr(self, 'nn_note'):
            return dict(DEFAULT_NN)
        on = self.kind_vars['mlp'].get()
        for w in self.nn_widgets:
            w.configure(state='normal' if on else 'disabled')
        try:
            lo, hi, layers = int(self.nn_lo.get()), int(self.nn_hi.get()), int(self.nn_layers.get())
        except (tk.TclError, ValueError):
            self.nn_note.configure(text='whole numbers only', foreground='#b3261e')
            return None
        if not (1 <= lo <= hi <= MAX_NEURONS and 1 <= layers <= MAX_LAYERS):
            self.nn_note.configure(text=f'neurons 1-{MAX_NEURONS}, layers 1-{MAX_LAYERS}', foreground='#b3261e')
            return None
        n_in = max(1, sum(v.get() for v in self.checks.values())) if hasattr(self, 'checks') else len(ALL_FEATS)
        n_cls = 3 if self.target.get() == 'dir' else 2
        p_lo, p_hi = nn_parameters(n_in, lo, layers, n_cls), nn_parameters(n_in, hi, layers, n_cls)
        short = lambda x: f'{x:,}' if x < 10_000 else (f'{x / 1000:.0f}k' if x < 1_000_000 else f'{x / 1e6:.1f}M')
        span = short(p_lo) if lo == hi else f'{short(p_lo)}-{short(p_hi)}'
        if not on:
            self.nn_note.configure(text='(not ticked)', foreground='#555')
        else:
            text = f'= {span} parameters'
            df = self.prices.get(self.tf()) if hasattr(self, 'prices') else None
            warn = df is not None and p_hi > 0.7 * 0.7 * len(df)
            if warn:
                text += ' (!)'
            self.nn_note.configure(text=text, foreground='#9a6700' if warn else '#555')
        return {'h': (lo, hi), 'layers': layers}

    def _update_variation_note(self):
        """Explains in plain words what the chosen variation does to each new model."""
        try:
            v = int(self.variation.get())
        except (tk.TclError, ValueError):
            return
        if not 1 <= v <= 100:
            self.variation_note.configure(text='choose 1 to 100', foreground='#b3261e')
            return
        sigma, flip, kind_p = variation_rates(v)
        n_in = max(1, sum(x.get() for x in self.checks.values())) if hasattr(self, 'checks') else len(ALL_FEATS)
        word = 'tiny' if v <= 5 else 'small' if v <= 15 else 'medium' if v <= 30 else 'big' if v <= 60 else 'very big'
        self.variation_note.configure(
            text=f'{word}: ~{flip * n_in:.1f} inputs switched', foreground='#555')

    def _on_decimals_change(self):
        if not hasattr(self, 'rule_out'):
            return
        self._render_results()
        self._draw_chart()
        self._refresh_memory_label()
        self._render_rule()
        self._draw_rule_chart()
        self._show_signal()
        if self.compare_win is not None and self.last_compare is not None:
            self._fill_compare(self.last_compare)

    def _sync_goal(self):
        """'Big move or quiet' does not say up or down, so it cannot be traded: its goal is the score."""
        was_disabled = str(self.goal_btns['profit'].cget('state')) == 'disabled'
        is_vol = self.target.get() == 'vol'
        for g in MONEY_GOALS:
            self.goal_btns[g].configure(state='disabled' if is_vol else 'normal')
        if is_vol:
            self.goal.set('score')
        elif was_disabled:
            self.goal.set('steady')

    def _goal(self):
        return 'score' if self.target.get() == 'vol' else self.goal.get()

    def _key(self):
        return mem_key(self.target.get(), self._goal(), self.tf(), self.horizon.get())

    def _on_goal_change(self):
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _show_prediction_choice(self):
        """Puts the chosen prediction and time ahead in the two lists, and explains the time ahead."""
        self.target_box.set(TARGETS[self.target.get()])
        h = self.horizon.get()
        self.horizon_box.set(HORIZONS[h][0])
        tf = self.tf() if hasattr(self, 'timeframe') else '5m'
        hb = horizon_bars(h, tf) if TIMEFRAMES[tf]['ai'] and not HORIZONS[h][3] else None
        when = {'3h': '3 market hours later', '12h': '12 hours later: the next opening price (market closed)',
                '1d': 'same time, next market day', '3d': 'same time, 3 market days later'}[h]
        self.horizon_note.configure(text=f'Price {when}' + (f' = {hb} bars ahead.' if hb else '.')
                                    + f' Big move = more than {thresh_for(h):.2%}.')

    def _set_target(self, key):
        self.target.set(key)
        self._show_prediction_choice()

    def _on_target_pick(self):
        self.target.set({v: k for k, v in TARGETS.items()}[self.target_box.get()])
        self._on_target_change()

    def _on_horizon_pick(self):
        self.horizon.set({v[0]: k for k, v in HORIZONS.items()}[self.horizon_box.get()])
        self._show_prediction_choice()
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _on_target_change(self):
        self._sync_goal()
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _on_tf_change(self):
        self._show_prediction_choice()
        self._refresh_memory_label()
        self._update_note()
        if self.tf() in self.prices:
            self._refresh_prices()
        else:
            self._refresh_prices(first=True)

    def _is_busy(self):
        return self.worker is not None and self.worker.is_alive()

    # ------------------------------------------------------------ price data and live refresh
    def _load_prices(self, tf, quick):
        """Runs in a background thread. Updates the archive and the cache, and reports to the window."""
        period = TIMEFRAMES[tf]['quick'] if (quick and tf in self.full_loaded) else TIMEFRAMES[tf]['full']
        df, rep, live, err = update_archive(tf, period)
        if period == TIMEFRAMES[tf]['full']:
            self.full_loaded.add(tf)
        self.prices[tf] = df
        for k in [k for k in list(self.built) if k[0] == tf]:
            self.built.pop(k, None)       # the AI inputs are rebuilt from the new bars at the next Start
        self.q.put(('data', tf, data_summary(df, rep, tf, err), live, datetime.now()))
        w = self.watch
        if w is not None and w['tf'] == tf:
            self.q.put(('signal', watch_signal(df, w)))
        return df

    def _get_prices(self, tf):
        return self.prices[tf] if tf in self.prices else self._load_prices(tf, quick=False)

    def _view(self, tf, hist):
        """The bars of the chosen source, cut to the chosen history length."""
        df = self._get_prices(tf)
        days = HISTORY.get(hist)
        if days:
            df = df[df.index >= df.index[-1] - pd.Timedelta(days=days)]
        return df

    def _get_built(self, tf, hist, horizon=None):
        horizon = horizon or self.horizon.get()
        key = (tf, hist, horizon)
        if key not in self.built:
            self.q.put(('info', f'Preparing the AI inputs from the {TIMEFRAMES[tf]["short"]} bars ({hist})...'))
            self.built[key] = build_data(self._view(tf, hist), tf, horizon)
        return self.built[key]

    def _on_history_change(self):
        self._update_note()
        self.rule_note.configure(text=f'Will use the last {self.history_len.get()} of data.', foreground='#555')

    def _refresh_prices(self, first=False):
        """Refreshes the source shown at the top and the source of the watched rule (for alerts).
        Each source downloads in its own background thread, so a slow source never blocks another."""
        self._schedule_live()
        tfs = [self.tf()]
        if self.watch is not None and self.watch['tf'] not in tfs:
            tfs.append(self.watch['tf'])
        for tf in tfs:
            self._refresh_one(tf)

    def _refresh_one(self, tf):
        w = self.live_workers.get(tf)
        if w is not None and w.is_alive():
            return                       # this source is still downloading
        if tf == self.tf():
            self.data_label.configure(text=f'Downloading the newest SPY {TIMEFRAMES[tf]["short"]} prices...',
                                      foreground='#1a5fb4')

        def work():
            try:
                self._load_prices(tf, quick=True)    # the first download of a source is always the full one
            except Exception as e:
                self.q.put(('data_error', tf, f'{type(e).__name__}: {e}'))
        self.live_workers[tf] = threading.Thread(target=work, daemon=True)
        self.live_workers[tf].start()

    def _schedule_live(self):
        """Next refresh: 30 seconds after the next 5-minute bar closes (e.g. 10:05:30), so a signal is
        seen as soon as the bar that makes it is finished."""
        if self.live_job is not None:
            self.after_cancel(self.live_job)
            self.live_job = None
        if self.auto_refresh.get() and not (self.selftest and '--live' not in sys.argv):
            now = time.time()
            step = LIVE_EVERY_MS / 1000
            nxt = (now // step + 1) * step + REFRESH_AFTER_CLOSE_S
            if nxt - now < 5:
                nxt += step
            self.live_job = self.after(int((nxt - now) * 1000), self._refresh_prices)

    # ------------------------------------------------------------ saved models
    def _refresh_memory_label(self):
        if not hasattr(self, 'mem_label'):
            return
        t, goal, tf = self.target.get(), self._goal(), self.tf()
        m = load_memory().get(self._key())
        name = (f'{SHORT_NAME[t]} {horizon_text(self.horizon.get())}, goal {GOAL_NAME[goal]}, '
                f'{TIMEFRAMES[tf]["short"]} bars')
        if m and m.get('models'):
            best = max(s['selection_score'] for s in m['models'])
            what = {'profit': f'best choosing-period profit {self.p(best, sign=True)}',
                    'steady': f'best worst-third profit {self.p(best, sign=True)}'}.get(
                goal, f'best choosing-period score {self.p(best)}')
            self.mem_label.configure(
                text=f'{name}: {len(m["models"])} best models saved from {m["runs"]} run(s), '
                     f'{m["generations"]} generations in total ({what}, '
                     f'saved {m["updated"]}). The next run starts from them.', foreground='#1e7b34')
            self.compare_btn.configure(state='disabled' if self._is_busy() else 'normal')
        else:
            self.mem_label.configure(text=f'{name}: nothing saved yet. The next run starts fresh.',
                                     foreground='#555')
            self.compare_btn.configure(state='disabled')

    def _reset_memory(self):
        from tkinter import messagebox
        if not messagebox.askyesno('Forget saved models',
                                   'Forget all saved models (every prediction type, goal and bar size)?\n\n'
                                   'The next run will start fresh. '
                                   'The old file is kept as a backup in the spy_trading_lab folder.'):
            return
        backup = reset_memory()
        self._refresh_memory_label()
        self.status.configure(text='Saved models forgotten. Runs now start fresh.'
                                   + (f' Backup: {os.path.basename(backup)}' if backup else ''),
                              foreground='#1e7b34')

    # ------------------------------------------------------------ AI chart
    def _draw_chart(self):
        ax = self.ax
        ax.clear()
        if getattr(self, 'wf_result', None) and not self.history:
            self._draw_walk_forward(ax, self.wf_result)
            return
        running = self.history and hasattr(self, 'run_info')
        target = self.run_info[0] if running else self.target.get()
        goal = self.run_info[4] if running else self._goal()
        money = goal in MONEY_GOALS
        if money:
            ax.axhline(0, color='#555', linestyle='--', linewidth=1, label='Break-even (0%)')
        else:
            ax.axhline(CHANCE[target], color='#999', linestyle='--', linewidth=1, label='Chance')
        if self.history:
            g = [h['gen'] for h in self.history]
            best = [h['best'] for h in self.history]
            if goal == 'steady' and all(h.get('best_pnl') is not None for h in self.history):
                ax.plot(g, [h['best_pnl'] for h in self.history], linestyle=':', marker='.', color='#1a5fb4',
                        alpha=0.6, label='Best model: total profit')
            ax.plot(g, best, marker='o', color='#1a5fb4',
                    label='Best model: worst third' if goal == 'steady' else 'Best model so far')
            ax.plot(g, [h['median'] for h in self.history], marker='.', color='#e66100', label='Median of generation')
            if money:
                if any(b > 0 for b in best):
                    ax.fill_between(g, 0, best, where=[b > 0 for b in best], color='#1e7b34', alpha=0.12,
                                    interpolate=True, label='Best model makes money')
                if any(b < 0 for b in best):
                    ax.fill_between(g, 0, best, where=[b < 0 for b in best], color='#b3261e', alpha=0.12,
                                    interpolate=True, label='Best model loses money')
            ax.set_xlim(0.5, max(int(self.n_gens.get()), len(g)) + 0.5)
        from matplotlib.ticker import MaxNLocator
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_xlabel('Generation')
        if goal == 'profit':
            ax.set_ylabel('Profit in the choosing\nperiod (after costs)')
            ax.set_title('Goal: most profit. Above the dashed line = making money', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        elif goal == 'steady':
            ax.set_ylabel('Profit in the worst third\nof the choosing period')
            ax.set_title('Goal: steady profit. Above the dashed line = made money in every third', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        else:
            ax.set_ylabel('Guess score in the\nchoosing period')
            ax.set_title('Goal: most correct guesses. Above the dashed line = better than chance', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------ AI run control
    def _busy(self, busy):
        state = 'disabled' if busy else 'normal'
        self.start_btn.configure(state=state)
        self.until_btn.configure(state=state)
        self.wf_btn.configure(state=state)
        self.rule_btn.configure(state=state)
        self.stop_btn.configure(state='disabled')
        self.reset_btn.configure(state=state)
        self.compare_btn.configure(state='disabled')
        if not busy:
            self._refresh_memory_label()

    def _ai_allowed(self):
        if TIMEFRAMES[self.tf()]['ai']:
            return True
        self.status.configure(text='The AI works on 5-minute or hourly bars (it predicts 3 hours ahead). '
                                   'Choose one of those at the top. Daily bars are for the Simple rule tab.',
                              foreground='#b3261e')
        return False

    def _start_until(self):
        """Asks how many tries at most, then starts "Train until profitable"."""
        if not self._ai_allowed():
            return
        if self.target.get() == 'vol':
            self.status.configure(text='"Big move or quiet" does not say up or down, so it cannot make a profit. '
                                       'Choose "Up or down only" or "Up, down or sideways".', foreground='#b3261e')
            return
        ask = self._ask_until()
        if ask:
            pct, n = ask
            self._start(until_tries=n, profit_target=pct / 100)

    def _ask_until(self):
        """Small window: the profit to reach in the final test, and the most tries. Returns (%, tries) or None."""
        win = tk.Toplevel(self)
        win.title('Train until X% profit')
        win.transient(self)
        win.resizable(False, False)
        ttk.Label(win, justify='left', wraplength=520, padding=(14, 12, 14, 6), text=(
            'Fresh runs are made one after the other, each one the size chosen in the AI tab '
            f'({self.size_note.cget("text")}), until the champion reaches your profit in the final test '
            '(after costs).\n\n'
            f'The newest {CHECK_SHARE:.0%} of the bars are kept aside: no try ever sees them. The winner is tested '
            'on them once at the end, to show if its profit was real or luck.\n\n'
            'The first try starts from your saved best models. Each try saves its best models when it ends, '
            'and the next try continues from them, so nothing is lost.\n\n'
            'The higher the profit you ask for, the more tries it takes, and the more the winner is picked by luck: '
            'the check period is the honest result.')).pack(anchor='w')
        form = ttk.Frame(win, padding=(14, 0))
        form.pack(anchor='w')
        pct = tk.StringVar(value=getattr(self, 'last_target_pct', '0'))
        tries = tk.StringVar(value=getattr(self, 'last_tries', '20'))
        ttk.Label(form, text='Profit needed in the final test (%):').grid(row=0, column=0, sticky='w', pady=3)
        e = ttk.Entry(form, textvariable=pct, width=8)
        e.grid(row=0, column=1, sticky='w', padx=6)
        ttk.Label(form, text='0 = any profit', foreground='#555').grid(row=0, column=2, sticky='w')
        ttk.Label(form, text='At most how many tries:').grid(row=1, column=0, sticky='w', pady=3)
        ttk.Spinbox(form, from_=1, to=500, textvariable=tries, width=6).grid(row=1, column=1, sticky='w', padx=6)
        err = ttk.Label(win, text='', foreground='#b3261e', padding=(14, 2))
        err.pack(anchor='w')
        answer = []

        def ok():
            try:
                v = float(pct.get().replace(',', '.').replace('%', '').strip())
                n = int(tries.get())
            except ValueError:
                err.configure(text='Write a number for the profit (for example 5) and a whole number of tries.')
                return
            if not (0 <= v <= 1000 and 1 <= n <= 500):
                err.configure(text='Profit: 0 to 1000 %.  Tries: 1 to 500.')
                return
            self.last_target_pct, self.last_tries = pct.get(), tries.get()
            answer.append((v, n))
            win.destroy()
        bb = ttk.Frame(win, padding=(14, 4, 14, 12))
        bb.pack(anchor='e', fill='x')
        ttk.Button(bb, text='Cancel', command=win.destroy).pack(side='right')
        ttk.Button(bb, text='Start', style='Big.TButton', command=ok).pack(side='right', padx=8)
        win.bind('<Return>', lambda _: ok())
        win.bind('<Escape>', lambda _: win.destroy())
        e.focus_set()
        e.select_range(0, 'end')
        win.grab_set()
        self.wait_window(win)
        return answer[0] if answer else None

    def _start_walk_forward(self):
        if not self._ai_allowed():
            return
        if self.target.get() == 'vol':
            self.status.configure(text='"Big move or quiet" does not say up or down, so it cannot make a profit. '
                                       'Choose "Up or down only" or "Up, down or sideways".', foreground='#b3261e')
            return
        tf, hist = self.tf(), self.history_len.get()
        try:
            n = len(walk_windows(self._get_built(tf, hist).index, tf))
        except Exception as e:
            self.status.configure(text=f'Could not prepare the data: {e}', foreground='#b3261e')
            return
        if n < 2:
            self.status.configure(text='Not enough data for a walk-forward test. Use hourly bars or a longer history.',
                                  foreground='#b3261e')
            return
        word = WF_PERIOD[tf][1]
        mins = getattr(self, 'est_minutes', 1) * n * 0.8
        when = f'{mins / 60:.1f} hours' if mins >= 90 else f'{max(1, round(mins))} minutes'
        from tkinter import messagebox
        if not messagebox.askokcancel('Walk-forward test', (
                f'The lab will test the AI {n} times, one {word} after the other, on the newest half of the '
                f'{TIMEFRAMES[tf]["short"]} bars.\n\n'
                f'For each {word}, a fresh AI run (the size chosen in the AI tab) learns ONLY on the bars before '
                f'that {word}, then its champion trades the {word} once. This is how the lab would do if you had '
                'used it for real.\n\n'
                f'It will take about {when}. To make it faster, use fewer generations or models, '
                'or untick "Neural network".\n\nSaved best models are not used or changed.'), parent=self):
            return
        self._start(walk_forward=True)

    def _start(self, until_tries=None, profit_target=0.0, walk_forward=False):
        if not self._ai_allowed():
            return
        feats = [k for k in ALL_FEATS if self.checks[k].get()]
        if not feats:
            self.status.configure(text='Tick at least one input first.', foreground='#b3261e')
            return
        try:
            n_gens, n_models = int(self.n_gens.get()), int(self.n_models.get())
        except (tk.TclError, ValueError):
            self.status.configure(text='Generations and models must be whole numbers.', foreground='#b3261e')
            return
        if n_gens < 1 or n_models < 10:
            self.status.configure(text='Use at least 1 generation and 10 models.', foreground='#b3261e')
            return
        target, goal, tf, hist = self.target.get(), self._goal(), self.tf(), self.history_len.get()
        horizon = self.horizon.get()
        kinds = self._kinds()
        if not kinds:
            self.status.configure(text='Tick at least one kind of model.', foreground='#b3261e')
            return
        nn = self._nn()
        if nn is None:
            self.status.configure(text='Check the neural network size (neurons and layers).', foreground='#b3261e')
            return
        # Saved models of a kind that is not ticked are left out of this run (they stay saved).
        seeds = [g for g in unpack_saved(load_memory().get(mem_key(target, goal, tf, horizon), {}).get('models', []),
                                         feats)
                 if g['kind'] in kinds]
        try:
            variation = int(self.variation.get())
        except (tk.TclError, ValueError):
            variation = 0
        if not 1 <= variation <= 100:
            self.status.configure(text='"How different from the best" must be between 1 and 100 %.',
                                  foreground='#b3261e')
            return
        self.run_info = (target, feats, n_gens, n_models, goal, tf)
        self.history, self.last_result, self.error_text = [], None, ''
        self.until_log, self.until_result, self.until_try = [], None, None
        self.wf_log, self.wf_result = [], None
        self.seed_note = (f'Starting from {len(seeds)} saved models from earlier runs '
                          f'(plus {max(0, n_models - len(seeds))} new random ones).' if seeds else '')
        if until_tries:
            goal_txt = 'any profit' if profit_target <= 0 else f'at least {profit_target:+.2%}'.replace('.00%', '%')
            self.seed_note = (f'TRAIN UNTIL {goal_txt.upper()} in the final test: at most {until_tries} {"try" if until_tries == 1 else "tries"}, each '
                              f'continuing from the best models saved so far ({len(seeds)} saved at the start). The '
                              f'newest {CHECK_SHARE:.0%} of the bars are kept aside as the check period.')
        if walk_forward:
            self.seed_note = (f'WALK-FORWARD TEST: one fresh AI run per {WF_PERIOD[tf][1]}, each learning only on '
                              'the bars before the period it trades.')
        self._draw_chart()
        self._render_results()
        self.gen_bar.configure(maximum=n_gens, value=0)
        self.model_bar.configure(maximum=n_models, value=0)
        self.gen_label.configure(text=f'Generations: 0 of {n_gens}')
        self.model_label.configure(text=f'Models in this generation: 0 of {n_models}')
        self._busy(True)
        self.stop_btn.configure(state='normal')
        self.stop.clear()

        def work():
            try:
                if walk_forward:
                    run_walk_forward(self._get_built(tf, hist, horizon), tf, target, feats, n_gens, n_models,
                                     self.q.put, self.stop, goal, variation, kinds, nn, horizon)
                elif until_tries:
                    run_until_profitable(self._get_built(tf, hist, horizon), tf, target, feats, n_gens, n_models,
                                         self.q.put, self.stop, goal, variation, kinds, nn, until_tries,
                                         profit_target, horizon, seeds)
                else:
                    run_search(self._get_built(tf, hist, horizon), tf, target, feats, n_gens, n_models, self.q.put,
                               self.stop, seeds, goal, variation, kinds, nn, horizon=horizon)
            except Exception as e:
                self.q.put(('error', f'{type(e).__name__}: {e}'))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _stop(self):
        self.stop.set()
        self.status.configure(text='Stopping after the current model...', foreground='#b3261e')

    def _poll(self):
        try:
            while True:
                self._handle(self.q.get_nowait())
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _handle(self, msg):
        kind = msg[0]
        if kind == 'info':
            self.status.configure(text=msg[1], foreground='#1a5fb4')
        elif kind == 'data':
            _, tf, text, live, when = msg
            if tf == self.tf():
                self.data_label.configure(text=text, foreground='#555')
                if live:
                    t, price = live
                    at = f'close of {t:%a %Y-%m-%d}' if tf == '1d' else f'{t:%a %H:%M} New York'
                    self.live_label.configure(text=f'SPY {price:,.2f} $ at {at} '
                                                   f'(checked {when:%H:%M:%S})')
            self._update_note()
        elif kind == 'progress':
            if msg[1] == self.tf():
                self.data_label.configure(text=msg[2], foreground='#1a5fb4')
        elif kind == 'data_error':
            if msg[1] == self.tf():
                self.data_label.configure(text=f'Price download problem: {msg[2]}', foreground='#b3261e')
            if self.watch is not None and msg[1] == self.watch['tf'] and hasattr(self, 'paper_label'):
                self.paper_label.configure(text=f'Price problem for the watched rule: {msg[2][:120]}',
                                           foreground='#b3261e')
        elif kind == 'signal':
            self.rule_signal = msg[1]
            self._show_signal()
            self._maybe_alert(msg[1])
            self._show_paper()
        elif kind == 'model':
            _, gen, i, n, done, total, eta = msg
            self.model_bar.configure(value=i)
            self.model_label.configure(text=f'Models in generation {gen}: {i} of {n}')
            m, s = divmod(int(eta), 60)
            pre = f'{self.until_try[2]} {self.until_try[0]} of {self.until_try[1]}: ' if self.until_try else ''
            self.status.configure(text=f'{pre}Running... {done:,} of {total:,} models done  |  about {m} min {s:02d} s left',
                                  foreground='#1a5fb4')
        elif kind == 'gen':
            h = msg[1]
            self.history.append(h)
            self.gen_bar.configure(value=h['gen'])
            self.gen_label.configure(text=f'Generations: {h["gen"]} of {self.run_info[2]}')
            self._render_results()
            self._draw_chart()
        elif kind == 'done':
            r = msg[1]
            save_memory(r['memory_key'], r['elites'], r['generations'], started_fresh=r['started_from_memory'] == 0)
            self.last_result = r
            self._render_results()
            self._finish('Finished. The best models were saved for the next run.')
        elif kind == 'stopped':
            _, gens_done, key, elites, fresh = msg
            if elites:
                save_memory(key, elites, gens_done, started_fresh=fresh)
                self._finish(f'Stopped after {gens_done} full generations. No final test was run. '
                             f'The best models so far were saved.')
            else:
                self._finish('Stopped before the first generation finished. Nothing was saved.')
        elif kind == 'compare':
            self.last_compare = msg[1]
            self._show_compare(msg[1])
            self._busy(False)
            self.status.configure(text='Comparison ready (see the new window).', foreground='#1e7b34')
            if self.selftest:
                self.after(1000, self._selftest_shot)
        elif kind == 'rule_done':
            self.rule_result = msg[1]
            self.rule_signal = msg[1]['signal']
            r = msg[1]
            # From now on the lab watches the rule chosen in this run, and alerts on its signals.
            old = self.watch or {}
            same = (old.get('tf') == r['tf'] and old.get('params') == r['chosen']
                    and old.get('trend_len') == r['trend_len'] and old.get('cost') == r['cost'])
            past = list(old.get('past_paper', []))
            if old and not same:          # different settings: the old paper log ends, a new one starts
                past.append({k: old[k] for k in ('tf', 'params', 'trend_len', 'cost') if k in old}
                            | {'paper_start': str(paper_start_of(old)), 'ended': str(pd.Timestamp.now(tz=NY))})
            self.watch = {'tf': r['tf'], 'params': r['chosen'], 'trend_len': r['trend_len'], 'cost': r['cost'],
                          'set': datetime.now().strftime('%Y-%m-%d %H:%M'), 'alerts_on': bool(self.alerts_on.get()),
                          'paper_start': str(paper_start_of(old)) if same else str(pd.Timestamp.now(tz=NY)),
                          'past_paper': past[-20:],
                          'last_alert': old.get('last_alert'), 'history': old.get('history', [])}
            save_watch(self.watch)
            self._show_watch()
            sig = r['signal']
            if self.selftest and '--alert' in sys.argv:
                sig = dict(sig, order='buy')        # pretend the newest bar gave a BUY, to test the alert
            self._maybe_alert(sig)
            self._busy(False)
            self._render_rule()
            self._draw_rule_chart()
            self._show_signal()
            if self.selftest:
                self.after(800, self._selftest_shot)
        elif kind == 'rule_error':
            self._busy(False)
            self.rule_out.insert('end', f'\nERROR: {msg[1]}\n', 'bad')
            if self.selftest:
                self.after(800, self._selftest_shot)
        elif kind == 'try':
            _, k, n, check_txt = msg
            self.until_try = (k, n, 'Try')
            self.history = []
            self.until_check_txt = check_txt
            self.gen_bar.configure(value=0)
            self.status.configure(text=f'Try {k} of {n}: a fresh run... (check period kept aside: {check_txt})',
                                  foreground='#1a5fb4')
            self._render_results()
            self._draw_chart()
        elif kind == 'wf_window':
            _, k, n, span, word = msg
            self.until_try = (k, n, f'Test {word}')
            self.history = []
            self.gen_bar.configure(value=0)
            self.status.configure(text=f'Test {word} {k} of {n} ({span}): learning on the bars before it...',
                                  foreground='#1a5fb4')
            self._render_results()
            self._draw_chart()
        elif kind == 'wf_window_done':
            self.wf_log.append(msg[1])
            self._render_results()
        elif kind == 'wf_done':
            self.wf_result = msg[1]
            self.history = []
            self._render_results()
            self._draw_chart()
            self._finish(f'Walk-forward test finished: {len(msg[1]["rows"])} {msg[1]["period_word"]}s tested. '
                         'See the checklist at the end of the results box.')
        elif kind == 'wf_stopped':
            self.history = []
            self._render_results()
            self._finish(f'Stopped after {len(msg[1])} tested periods. Nothing was saved.')
        elif kind == 'until_saved':
            _, key, elites, gens, fresh = msg
            save_memory(key, elites, gens, started_fresh=fresh)
            self._refresh_memory_label()
        elif kind == 'try_done':
            self.until_log.append(msg[1])
            self._render_results()
        elif kind == 'until_done':
            self.until_result = msg[1]
            self.last_result = msg[1].get('winner')
            self.history = []
            self._render_results()
            aim = self._aim_text(msg[1])
            if self.last_result is None:
                self._finish(f'No try reached {aim} in the final test after {len(msg[1]["tries"])} tries.')
            else:
                self._finish(f'Reached {aim} in the final test on try {len(msg[1]["tries"])}. '
                             'See the check-period result at the end of the results box.')
        elif kind == 'until_stopped':
            self.history = []
            self._render_results()
            self._finish(f'Stopped after {len(msg[1])} finished tries. Nothing was saved.')
        elif kind == 'error':
            self.error_text = msg[1]
            self._render_results()
            self._finish('An error happened. See the results box.')

    def _finish(self, text):
        self._busy(False)
        self.status.configure(text=text, foreground='#1e7b34')
        if self.selftest:
            if '--compare' in sys.argv:
                self.after(300, self._compare)
            else:
                self.after(800, self._selftest_shot)

    # ------------------------------------------------------------ AI results text (redrawn when decimals change)
    def _render_results(self):
        o = self.out
        o.delete('1.0', 'end')
        if self.seed_note:
            o.insert('end', self.seed_note + '\n', 'warn')
        for w in getattr(self, 'wf_log', []):
            o.insert('end', f'{w["n"]:>3}. {w["span"]}:  AI ')
            o.insert('end', f'{self.p(w["ai"], sign=True):>8}', 'good' if w['ai'] > 0 else 'bad')
            o.insert('end', f'  | holding SPY {self.p(w["hold"], sign=True):>8}  | ')
            better = w['ai'] > w['hold']
            o.insert('end', 'AI better' if better else 'holding better', 'good' if better else 'bad')
            o.insert('end', f'  | {w["trades"]} trade{"" if w["trades"] == 1 else "s"} | {kind_name(w["kind"])}\n')
        for t in getattr(self, 'until_log', []):
            pnl = t['test_pnl']
            o.insert('end', f'Try {t["try"]:>3}: final-test profit ')
            o.insert('end', self.p(pnl, sign=True), 'good' if pnl > 0 else 'bad')
            o.insert('end', f'  (worst third {self.p(t["test_steady"], sign=True)}, {kind_name(t["kind"])}'
                            + (f', {t["saved"]} best models saved' if 'saved' in t else '') + ')\n')
        for h in self.history:
            prof = h.get('goal') in MONEY_GOALS
            what = {'profit': 'profit', 'steady': 'worst-third profit'}.get(h.get('goal'), 'score')
            o.insert('end', f'Generation {h["gen"]:>3}: best {what} {self.p(h["best"], sign=prof)} | '
                            f'median {self.p(h["median"], sign=prof)} '
                            f'| best: {kind_name(h["best_kind"])} with {h["best_inputs"]} inputs\n')
        if self.last_result:
            self._write_result(self.last_result)
        if getattr(self, 'wf_result', None):
            self._write_walk_forward(self.wf_result)
        if getattr(self, 'until_result', None):
            self._write_until(self.until_result)
        if self.error_text:
            o.insert('end', f'\nERROR: {self.error_text}\n', 'bad')
        o.see('end')

    def _write_walk_forward(self, w):
        o, rows = self.out, w['rows']
        n = len(rows)
        word = w['period_word']
        ai = sum(r['ai'] for r in rows)
        hold = sum(r['hold'] for r in rows)
        n_prof = sum(r['ai'] > 0 for r in rows)
        n_beat = sum(r['ai'] > r['hold'] for r in rows)
        trades = sum(r['trades'] for r in rows)
        worst = min(rows, key=lambda r: r['ai'])
        o.insert('end', f'\nWALK-FORWARD TEST - {n} {word}s, {rows[0]["span"][:10]} to {rows[-1]["span"][-10:]}, '
                        f'{w["minutes"]} min\n', 'h')
        o.insert('end', f'Each {word} was traded by a champion that learned only on the bars before it.\n')
        o.insert('end', f'Total, adding up the {word}s: AI {self.p(ai, sign=True)} vs holding SPY '
                        f'{self.p(hold, sign=True)} (after costs). Worst {word}: {self.p(worst["ai"], sign=True)} '
                        f'({worst["span"][:10]}).\n\n')
        o.insert('end', 'Checklist\n', 'h')
        checks = [
            (n_prof >= 0.6 * n, f'Made money in most {word}s: {n_prof} of {n} (needs 60% or more)'),
            (ai > hold, f'Did better than holding SPY in total: {self.p(ai, sign=True)} vs {self.p(hold, sign=True)}'),
            (n_beat > n / 2, f'Did better than holding SPY in most {word}s: {n_beat} of {n}'),
            (trades >= 100, f'Enough trades to judge: {trades:,} (needs 100 or more)'),
        ]
        for ok, text in checks:
            o.insert('end', ('  PASS  ' if ok else '  FAIL  ') + text + '\n', 'good' if ok else 'bad')
        o.insert('end', '\nWhat it means\n', 'h')
        if all(ok for ok, _ in checks):
            o.insert('end', '- It passed the walk-forward test. That is real evidence, though not a guarantee. '
                            'Next step: watch its alerts without money for a few weeks (paper trading).\n', 'good')
        else:
            o.insert('end', '- It did NOT pass. With these settings the AI has no advantage you can rely on: '
                            'do not trade it with money. Try other settings, or the simple rule.\n', 'bad')
        o.insert('end', f'- Saved to: {w["saved_to"]}\nResearch only. Not financial advice.\n')

    def _draw_walk_forward(self, ax, w):
        rows = w['rows']
        x = pd.to_datetime([r['end'] for r in rows], utc=True).tz_convert(NY)
        ax.plot(x, np.cumsum([r['ai'] for r in rows]), marker='o', color='#1a5fb4', label='AI (walk-forward)')
        ax.plot(x, np.cumsum([r['hold'] for r in rows]), marker='.', color='#e66100', label='Holding SPY')
        ax.axhline(0, color='#555', linestyle='--', linewidth=1, label='Break-even (0%)')
        ax.set_title(f'Walk-forward test: total profit after each {w["period_word"]} (after costs)', fontsize=9)
        ax.set_ylabel('Total profit\nso far')
        ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        import matplotlib.dates as mdates
        loc = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _aim_text(self, u):
        t = u.get('profit_target', 0)
        return 'a profit' if t <= 0 else f'{self.p(t, sign=True)} profit'

    def _write_until(self, u):
        o, t = self.out, u['target']
        nt = len(u['tries'])
        aim = self._aim_text(u)
        o.insert('end', f'\nTRAIN UNTIL {aim.upper()} - {nt} {"try" if nt == 1 else "tries"}, {u["minutes"]} min\n', 'h')
        if 'check' not in u:
            best = max((x['test_pnl'] for x in u['tries']), default=float('nan'))
            o.insert('end', f'- None of the {nt} tries reached {aim} in the final test (best try: '
                            f'{self.p(best, sign=True)}). The check period was not used.\n', 'bad')
            o.insert('end', f'- Saved to: {u["saved_to"]}\nResearch only. Not financial advice.\n')
            return
        o.insert('end', f'\nCHECK PERIOD, never seen by any try ({u["check_period"]}, {u["check_bars"]:,} bars, '
                        f'{u["check_days"]} days) - the honest result\n', 'h')
        self._table(o, t, [('Winning champion', u['check'])] + list(u['check_baselines'].items()))
        c = u['check']
        o.insert('end', '\nWhat it means\n', 'h')
        if nt == 1:
            o.insert('end', '- The winner was found on the first try. A final-test profit can still be luck, '
                            'which is why the check period matters.\n')
        else:
            o.insert('end', f'- The winner was found on try {nt}, after {nt - 1} {"try" if nt == 2 else "tries"} that '
                            f'missed {aim}. Its final-test profit came from retrying, so on its own it proves nothing: '
                            'some tries win by luck.\n')
        tp = u.get('profit_target', 0)
        if tp > 0:
            ok = c['pnl'] >= tp
            o.insert('end', f'- Target {self.p(tp, sign=True)}: on the check period it made {self.p(c["pnl"], sign=True)}, '
                            f'so it {"ALSO reached" if ok else "did NOT reach"} the target there. (The check period is '
                            f'{CHECK_SHARE:.0%} of the bars, shorter than the final test.)\n', 'good' if ok else 'bad')
        if c['pnl'] > 0:
            o.insert('end', f'- On the check period it ALSO made money ({self.p(c["pnl"], sign=True)} after costs). '
                            'That is real evidence, but on few days: watch its alerts for a few weeks before '
                            'trusting it with money.\n', 'good')
            hold = u['check_baselines'].get('Always UP (buy and hold)')
            if hold and hold['pnl'] >= c['pnl']:
                o.insert('end', f'- But simply holding SPY made {self.p(hold["pnl"], sign=True)} in the same days, '
                                'so the AI did not do better than holding.\n', 'warn')
        else:
            o.insert('end', f'- On the check period it LOST money ({self.p(c["pnl"], sign=True)} after costs): '
                            'its final-test profit was most likely luck.\n', 'bad')
        if u['check_days'] < 30:
            o.insert('end', f'- The check period is only {u["check_days"]} days. Hourly bars give a longer one.\n',
                     'warn')
        o.insert('end', f'- Saved to: {u["saved_to"]}\nResearch only. Not financial advice.\n')

    def _table(self, o, t, rows):
        w = 8 + self._decimals()
        if t == 'vol':
            o.insert('end', f'{"Strategy":<34}{"Guess score":>{w + 3}}{"Says BIG":>{w + 2}}{"Move if BIG":>{w + 5}}'
                            f'{"Move if QUIET":>{w + 7}}\n', 'h')
            for name, s in rows:
                o.insert('end', f'{name:<34}{self.p(s["bacc"]):>{w + 3}}{self.p(s["said_big"]):>{w + 2}}'
                                f'{self.p(s["move_big"]):>{w + 5}}{self.p(s["move_quiet"]):>{w + 7}}\n')
        else:
            third = 'Says SIDEWAYS' if t == 'dir' else 'Says UP'
            key = 'said_sideways' if t == 'dir' else 'said_up'
            o.insert('end', f'{"Strategy":<34}{"Guess score":>{w + 3}}{"Right":>{w}}{third:>{w + 5}}'
                            f'{"Profit/loss":>{w + 5}}{"Worst third":>{w + 5}}\n', 'h')
            for name, s in rows:
                o.insert('end', f'{name:<34}{self.p(s["bacc"]):>{w + 3}}{self.p(s["acc"]):>{w}}{self.p(s[key]):>{w + 5}}')
                for k in ('pnl', 'steady'):
                    v = s.get(k, float('nan'))
                    tag = 'good' if v > 0.00005 else ('bad' if v < -0.00005 else ())
                    o.insert('end', f'{self.p(v, sign=True):>{w + 5}}', tag)
                o.insert('end', '\n')

    def _write_result(self, r):
        t, o = r['target'], self.out
        tf = r.get('timeframe', '1h')
        o.insert('end', f'\nFINAL TEST on {TIMEFRAMES[tf]["short"]} bars never used for learning or choosing '
                        f'({r["test_period"]})\n', 'h')
        o.insert('end', f'Prediction: {SHORT_NAME[t]} {horizon_text(r.get("horizon", "3h"))}   |   '
                        f'chance level: {self.p(CHANCE[t])}   |   '
                        f'run time: {r["minutes"]} min   |   different from the best: '
                        f'{r.get("variation", DEFAULT_VARIATION)}%\n')
        kinds = r.get('kinds', ALL_KINDS)
        line = 'Kinds of model allowed: ' + ', '.join(kind_name(k) for k in kinds)
        nnr = r.get('neural_network')
        if 'mlp' in kinds and nnr:
            lo, hi = nnr['neurons']
            line += (f'   |   neural network: {lo if lo == hi else f"{lo} to {hi}"} neurons, '
                     f'{nnr["layers"]} layer{"s" if nnr["layers"] > 1 else ""}')
        o.insert('end', line + '\n\n')
        rows = [('AI champion', r['test'])]
        if r['test_without_news']:
            rows.append(('AI champion, news inputs removed', r['test_without_news']))
        rows += list(r['baselines_test'].items())
        self._table(o, t, rows)

        goal = r.get('goal', 'score')
        mk, prof = metric_of(goal), goal in MONEY_GOALS
        best_rule = max(r['baselines_test'].values(), key=lambda s: s[mk])[mk]
        champ, val = r['test'][mk], r['validation'][mk]
        word = {'profit': 'Profit', 'steady': 'Worst-third profit'}.get(goal, 'Guess score')
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', f'- Goal of this run: most {GOAL_NAME[goal]}.\n')
        if goal == 'steady':
            o.insert('end', '- "Worst third" = the bars are cut into 3 equal time blocks; it is the profit of the '
                            'worst block. Above 0% means it made money in every block.\n')
        if 'blocks' in r['test']:
            b = '  |  '.join(self.p(x, sign=True) for x in r['test']['blocks'])
            o.insert('end', f'- Champion\'s profit in each third of the final test: {b}\n')
        o.insert('end', f'- {word} in the choosing period {self.p(val, sign=prof)}, in the final test '
                        f'{self.p(champ, sign=prof)}. A big drop means the generations mostly memorised '
                        f'the choosing period.\n')
        margin = 0.0 if prof else 0.005
        if champ > best_rule + margin:
            o.insert('end', f'- The champion beat the best simple rule on {GOAL_NAME[goal]} '
                            f'({self.p(best_rule, sign=prof)}).\n', 'good')
        else:
            o.insert('end', f'- The champion did NOT beat the best simple rule on {GOAL_NAME[goal]} '
                            f'({self.p(best_rule, sign=prof)}).\n', 'bad')
        if t in ('dir', 'updown'):
            pnl = r['test']['pnl']
            o.insert('end', f'- Trading its signals would have {"made" if pnl > 0 else "lost"} {self.p(abs(pnl))} '
                            f'in the final test (after costs).\n', 'good' if pnl > 0 else 'bad')
        if r['test_without_news']:
            diff = champ - r['test_without_news'][mk]
            o.insert('end', f'- News inputs changed the final-test {word.lower()} by {self.p(diff, sign=True)}.\n')
        o.insert('end', f'- Champion: {kind_name(r["champion"]["kind"])} using: {inputs_text(r["champion"]["inputs"])}\n')
        if r.get('started_from_memory'):
            o.insert('end', f'- Careful: this run started from {r["started_from_memory"]} saved models. '
                            'The final test bars were looked at in earlier runs too, so the more runs '
                            'you chain, the less this test can be trusted. Press "Forget saved models" '
                            'for a fully fresh check.\n', 'warn')
        o.insert('end', f'- Saved to: {r["saved_to"]}\n')
        o.insert('end', 'Research only. Not financial advice.\n')

    # ------------------------------------------------------------ compare first vs latest
    def _compare(self):
        if not self._ai_allowed():
            return
        target, goal, key, tf = self.target.get(), self._goal(), self._key(), self.tf()
        hist, horizon = self.history_len.get(), self.horizon.get()
        entry = load_memory().get(key)
        if not entry or not entry.get('models'):
            self.status.configure(text='Nothing saved yet for this prediction type, goal and price source. Run it first.',
                                  foreground='#b3261e')
            return
        entry = dict(entry)
        if not entry.get('original'):
            entry['original'] = find_original_in_results(key) or entry['models'][0]
        self._busy(True)
        self.status.configure(text='Re-testing the first and the latest model on the same bars...',
                              foreground='#1a5fb4')

        def work():
            try:
                self.q.put(('compare', compare_models(self._get_built(tf, hist, horizon), tf, target, entry, goal,
                                                      horizon)))
            except Exception as e:
                self.q.put(('error', f'{type(e).__name__}: {e}'))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _show_compare(self, c):
        if self.compare_win is None or not self.compare_win.winfo_exists():
            win = tk.Toplevel(self)
            win.geometry('1000x740')
            win.protocol('WM_DELETE_WINDOW', self._close_compare)
            win.fig, win.ax, win.canvas = self._chart(win, 3.2)
            win.text = self._text_box(win, 20)
            self.compare_win = win
        self.compare_win.title(f'Compare first vs latest - {SHORT_NAME[c["target"]]}')
        self._fill_compare(c)
        self.compare_win.lift()

    def _close_compare(self):
        self.compare_win.destroy()
        self.compare_win = None

    def _fill_compare(self, c):
        win, t = self.compare_win, c['target']
        goal = c.get('goal', 'score')
        tf = c.get('timeframe', '1h')
        mk, prof = metric_of(goal), goal in MONEY_GOALS
        names = list(c['models'])
        colors = {'First': '#9a9a9a', 'Latest': '#1a5fb4', 'Best simple rule': '#e66100'}
        ax = win.ax
        ax.clear()
        x = np.arange(2)
        width = 0.26
        allv = [c['models'][n][k][mk] for n in names for k in ('val', 'test')]
        span = (max(allv + [0]) - min(allv + [0])) or 0.01
        for i, name in enumerate(names):
            m = c['models'][name]
            vals = [m['val'][mk], m['test'][mk]]
            bars_ = ax.bar(x + (i - 1) * width, vals, width, label=name, color=colors.get(name, '#555'))
            for b, v in zip(bars_, vals):
                below = prof and v < 0
                ax.text(b.get_x() + b.get_width() / 2, v - (0.02 * span if below else 0), self.p(v, sign=prof),
                        ha='center', va='top' if below else 'bottom', fontsize=8)
        ax.set_xticks(x, ['Choosing period (used to pick models)', f'Final test ({c["test_period"]})'])
        if prof:
            ax.axhline(0, color='#555', linestyle='--', linewidth=1, label='Break-even (0%)')
            ax.set_ylim(min(allv + [0]) - 0.12 * span, max(allv + [0]) + 0.12 * span)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
            if goal == 'steady':
                ax.set_ylabel('Profit in the worst third')
                ax.set_title('Goal: steady profit. Above the dashed line = made money in every third', fontsize=9)
            else:
                ax.set_ylabel('Profit after costs')
                ax.set_title('Goal: most profit. Above the dashed line = making money', fontsize=9)
        else:
            ax.axhline(CHANCE[t], color='#999', linestyle='--', linewidth=1, label='Chance')
            ax.set_ylim(max(0, min(allv + [CHANCE[t]]) - 0.03), min(1, max(allv) + 0.03))
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v))
            ax.set_ylabel('Guess score')
            ax.set_title('Goal: most correct guesses. Above the dashed line = better than chance', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        win.fig.tight_layout()
        win.canvas.draw_idle()

        o = win.text
        o.delete('1.0', 'end')
        o.insert('end', f'{SHORT_NAME[t]}, goal {GOAL_NAME[goal]}, {TIMEFRAMES[tf]["short"]} bars: '
                        f'first saved model vs latest, re-tested on the same bars\n', 'h')
        o.insert('end', f'Between them: {c["runs"]} run(s), {c["generations"]} generations in total. '
                        f'Chance level: {self.p(CHANCE[t])}.\n\n')
        o.insert('end', 'Choosing period (the data used to pick the models)\n', 'h')
        self._table(o, t, [(n, c['models'][n]['val']) for n in names])
        o.insert('end', f'\nFinal test ({c["test_period"]})\n', 'h')
        self._table(o, t, [(n, c['models'][n]['test']) for n in names])
        first, last = c['models']['First'], c['models']['Latest']
        dv = last['val'][mk] - first['val'][mk]
        dt = last['test'][mk] - first['test'][mk]
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', f'- In the choosing period the latest model\'s {GOAL_NAME[goal]} is {self.p(dv, sign=True)} '
                        f'vs the first.\n')
        o.insert('end', f'- In the final test the latest model\'s {GOAL_NAME[goal]} is {self.p(dt, sign=True)} '
                        f'vs the first.\n', 'good' if dt > 0.002 else ('bad' if dt < -0.002 else ()))
        if dv > 0.005 and dt <= 0.002:
            o.insert('end', '- The extra runs improved the choosing period but not the final test: '
                            'the later generations mostly memorised the choosing period.\n', 'warn')
        elif dt > 0.002:
            o.insert('end', '- The latest model also did better in the final test. Because the test bars were seen '
                            'in every run, confirm it with "Forget saved models" and a fresh run.\n', 'warn')
        o.insert('end', f'\nFirst ({first["saved"]}): {kind_name(first["kind"])} using: {inputs_text(first["inputs"])}\n')
        o.insert('end', f'Latest: {kind_name(last["kind"])} using: {inputs_text(last["inputs"])}\n')
        o.insert('end', f'Best simple rule (chosen on the choosing period): {c["models"]["Best simple rule"]["kind"]}\n')

    # ------------------------------------------------------------ simple rule tab
    def _read_rule_settings(self):
        def nums(key, cast):
            vals = [cast(x) for x in self.rule_vars[key].get().replace(';', ',').split(',') if x.strip()]
            if not vals:
                raise ValueError(f'"{key}" is empty')
            return sorted(set(vals))
        grid = {'entry_rsi': nums('entry_rsi', float), 'exit_ma': nums('exit_ma', int),
                'max_bars': nums('max_bars', int)}
        grid['entry_rsi'] = [int(x) if float(x).is_integer() else x for x in grid['entry_rsi']]
        trend = nums('trend', int)[0]
        cost = nums('cost', float)[0] / 100
        if min(grid['exit_ma']) < 1 or min(grid['max_bars']) < 1 or trend < 2 or not 0 <= cost < 0.05:
            raise ValueError('averages and bars must be 1 or more, cost between 0 and 5%')
        return grid, trend, cost

    def _run_rule(self):
        try:
            grid, trend, cost = self._read_rule_settings()
        except ValueError as e:
            self.rule_note.configure(text=f'Check the settings: {e}', foreground='#b3261e')
            return
        tf, hist = self.tf(), self.history_len.get()
        n = len(grid['entry_rsi']) * len(grid['exit_ma']) * len(grid['max_bars'])
        self.rule_note.configure(text=f'Trying {n} combinations on {TIMEFRAMES[tf]["short"]} bars '
                                      f'(last {hist})...', foreground='#1a5fb4')
        self._busy(True)

        def work():
            try:
                run_rule_study(self._view(tf, hist), tf, grid, trend, cost, self.q.put)
            except Exception as e:
                self.q.put(('rule_error', f'{type(e).__name__}: {e}'))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _rule_row(self, o, label, s):
        w = 7 + self._decimals()
        o.insert('end', f'{label:<36}')
        tag = 'good' if s['total'] > 0 else 'bad'
        o.insert('end', f'{self.p(s["total"], sign=True):>{w}}', tag)
        o.insert('end', f'{s["sharpe"]:>8.2f}{self.p(s["maxdd"]):>{w + 1}}{s["trades"]:>7d}'
                        f'{self.p(s["win"]):>{w}}{self.p(s["avg"], sign=True):>{w + 2}}{self.p(s["inmkt"]):>{w}}\n')

    def _rule_header(self, o):
        w = 7 + self._decimals()
        o.insert('end', f'{"Settings":<36}{"Return":>{w}}{"Sharpe":>8}{"Worst":>{w + 1}}{"Trades":>7}'
                        f'{"Win%":>{w}}{"AvgTrade":>{w + 2}}{"InMkt":>{w}}\n', 'h')

    def _render_rule(self):
        o = self.rule_out
        r = self.rule_result
        if r is None:
            return
        o.delete('1.0', 'end')
        tfs = TIMEFRAMES[r['tf']]['short']
        o.insert('end', f'{r["n_combos"]} combinations tried on {tfs} bars, uptrend = above the '
                        f'{r["trend_len"]}-bar average, cost {r["cost"] * 100:g}% per buy and per sell.\n')
        o.insert('end', f'\nSTEP 1 - LEARN ({r["spans"]["learn"]}): top {RULE_TOP} by Sharpe\n', 'h')
        self._rule_header(o)
        for p, s in r['learn_top']:
            self._rule_row(o, rule_label(p), s)
        o.insert('end', f'\nSTEP 2 - CHOOSE ({r["spans"]["choose"]}): the same {RULE_TOP}, best Sharpe wins\n', 'h')
        self._rule_header(o)
        for p, s in r['choose']:
            self._rule_row(o, ('> ' if p == r['chosen'] else '  ') + rule_label(p), s)
        o.insert('end', f'\nSTEP 3 - FINAL TEST, run once ({r["spans"]["test"]})\n', 'h')
        self._rule_header(o)
        self._rule_row(o, 'Rule: ' + rule_label(r['chosen']), r['test'])
        self._rule_row(o, 'Buy and hold SPY', r['buy_hold'])
        t, bh = r['test'], r['buy_hold']
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', 'Return = total over the period after costs.  Sharpe = return per unit of risk, per year '
                        '(higher is better).  Worst = biggest fall from a peak.  InMkt = share of bars holding SPY.\n')
        if t['sharpe'] > bh['sharpe']:
            o.insert('end', '- In the final test the rule had a BETTER Sharpe than buy and hold.\n', 'good')
        else:
            o.insert('end', '- In the final test the rule did NOT beat buy and hold on Sharpe.\n', 'bad')
        o.insert('end', f'- Rule {"made" if t["total"] > 0 else "lost"} {self.p(abs(t["total"]))}, buy and hold '
                        f'{"made" if bh["total"] > 0 else "lost"} {self.p(abs(bh["total"]))}.\n',
                 'good' if t['total'] > bh['total'] else 'bad')
        test_days = (r['test_index'][-1] - r['test_index'][0]).days
        if test_days < 60:
            o.insert('end', f'- The final test covers only {test_days} days. Choose a longer history ("Use the last") '
                            'for a more reliable test.\n', 'warn')
        o.insert('end', f'- Saved to: {r["saved_to"]}\nResearch only. Not financial advice.\n')

    def _draw_rule_chart(self):
        ax = self.rax
        ax.clear()
        r = self.rule_result
        if r is not None:
            idx = r['test_index']
            ax.plot(idx, r['test']['equity'] - 1, color='#1a5fb4', label='Rule: ' + rule_label(r['chosen']))
            ax.plot(idx, r['buy_hold']['equity'] - 1, color='#e66100', label='Buy and hold SPY')
            ax.axhline(0, color='#555', linestyle='--', linewidth=1, label='Break-even')
            ax.set_title(f'Final test, {TIMEFRAMES[r["tf"]]["short"]} bars ({r["spans"]["test"]})', fontsize=9)
            ax.legend(fontsize=8, loc='upper left')
            import matplotlib.dates as mdates
            loc = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
        else:
            ax.text(0.5, 0.5, 'Run the rule to see its final test here', ha='center', va='center',
                    transform=ax.transAxes, color='#777')
        ax.set_ylabel('Profit after costs')
        ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        ax.grid(alpha=0.3)
        self.rfig.tight_layout()
        self.rcanvas.draw_idle()

    def _show_signal(self):
        t = self.signal_text
        t.configure(state='normal')
        t.delete('1.0', 'end')
        s = self.rule_signal
        if s is None:
            t.insert('end', 'Run the rule first. Its signal then updates with every price refresh.')
        else:
            p = s['params']
            up = s['close'] > s['trend']
            daily = s.get('tf') == '1d'
            when = f'Day {s["time"]:%Y-%m-%d}' if daily else f'Bar {s["time"]:%Y-%m-%d %H:%M} New York'
            t.insert('end', f'{when}, settings {rule_label(p)}\n')
            t.insert('end', f'Close: {s["close"]:,.2f}\n')
            t.insert('end', f'Long average: {s["trend"]:,.2f}  ->  ')
            t.insert('end', 'uptrend\n' if up else 'NOT an uptrend\n', 'good' if up else 'bad')
            t.insert('end', f'RSI(2): {s["rsi2"]:.1f}  (buy needs below {p["entry_rsi"]})\n\n')
            if s['in_trade']:
                since = f'{s["entry_time"]:%Y-%m-%d}' if daily else f'{s["entry_time"]:%m-%d %H:%M}'
                msg = (f'IN A TRADE since {since}, {s["held"]} bar(s), '
                       f'{s["open_return"]:+.2%} so far.')
                t.insert('end', msg + '\n', 'big')
                if s['order'] == 'sell':
                    t.insert('end', 'Sell signal: SELL at the next bar\'s open.\n', 'bad')
            elif s['order'] == 'buy':
                t.insert('end', 'BUY signal: buy at the next bar\'s open.\n', ('big', 'good'))
            else:
                t.insert('end', 'No trade right now.\n', 'big')
            t.insert('end', 'Research only. Not financial advice.')
        t.configure(state='disabled')

    # ------------------------------------------------------------ alerts (you place the order yourself at your broker)
    def _on_alerts_toggle(self):
        if self.watch is not None:
            self.watch['alerts_on'] = bool(self.alerts_on.get())
            save_watch(self.watch)
        self._show_watch()

    def _show_watch(self):
        w = self.watch
        if w is None:
            self.watch_label.configure(text='Not watching a rule yet. Run the rule once: the lab then keeps '
                                            'watching the settings it chose, even after a restart.')
            return
        text = (f'Watching: SPY {TIMEFRAMES[w["tf"]]["short"]} bars, {rule_label(w["params"])} '
                f'(from the run of {w["set"]}). ')
        if not self.alerts_on.get():
            text += 'Alerts are OFF.'
        elif w['tf'] == '1d':
            text += 'Checked every 5 minutes; a daily signal appears after the 4 pm close.'
        else:
            text += 'Checked 30 seconds after each 5-minute bar closes, while this window is open.'
        if w.get('history'):
            text += f'\nLast alert: {w["history"][-1]}'
        self.watch_label.configure(text=text)
        self._show_paper()

    # ------------------------------------------------------------ paper trading (no money)
    def _paper_now(self):
        w = self.watch
        if w is None or w['tf'] not in self.prices:
            return None
        return paper_trading(self.prices[w['tf']], w)

    def _show_paper(self):
        """One line under the alerts: how the watched rule is doing since paper trading started."""
        if not hasattr(self, 'paper_label'):
            return
        w = self.watch
        if w is None:
            self.paper_label.configure(text='Starts when you run the rule.', foreground='#555')
        elif w['tf'] not in self.prices:
            self.paper_label.configure(text='Loading prices...', foreground='#555')
        else:
            pt = self._paper_now()
            if pt is None:
                self.paper_label.configure(text=f'Started {paper_start_of(w):%Y-%m-%d %H:%M}: waiting for new prices.',
                                           foreground='#555')
            else:
                self.paper_label.configure(
                    text=f'Since {pt["start"]:%Y-%m-%d}: rule {self.p(pt["total"], sign=True)}, '
                         f'holding SPY {self.p(pt["hold_total"], sign=True)}, {pt["n_closed"]} closed trades',
                    foreground='#1e7b34' if pt['total'] > pt['hold_total'] else '#b3261e')
        if self.paper_win is not None and self.paper_win.winfo_exists():
            self._fill_paper()

    def _open_paper(self):
        if self.paper_win is None or not self.paper_win.winfo_exists():
            win = tk.Toplevel(self)
            win.title('Paper trading log (no money)')
            win.geometry('980x760')
            win.fig, win.ax, win.canvas = self._chart(win, 3.0)
            win.text = self._text_box(win, 20)
            self.paper_win = win
        self._fill_paper()
        self.paper_win.lift()

    def _fill_paper(self):
        win, w = self.paper_win, self.watch
        o, ax = win.text, win.ax
        o.delete('1.0', 'end')
        ax.clear()
        o.insert('end', 'PAPER TRADING - what the watched rule would have done, without money\n', 'big')
        o.insert('end', 'Its settings were frozen when paper trading started, and only prices AFTER the start count: '
                        'a true test on new data. You still place real orders yourself at your broker.\n\n')
        pt = self._paper_now()
        if w is None:
            o.insert('end', 'Nothing to show yet: run the rule in the "Simple rule" tab first.\n')
        elif pt is None:
            o.insert('end', f'Rule: SPY {TIMEFRAMES[w["tf"]]["short"]} bars, {rule_label(w["params"])}.\n'
                            f'Started {paper_start_of(w):%Y-%m-%d %H:%M} New York time: waiting for new prices '
                            '(the market may be closed, or the prices are still loading).\n')
        else:
            daily = w['tf'] == '1d'
            fmt = '%Y-%m-%d' if daily else '%Y-%m-%d %H:%M'
            o.insert('end', f'Rule: SPY {TIMEFRAMES[w["tf"]]["short"]} bars, {rule_label(w["params"])}, uptrend = above '
                            f'the {w["trend_len"]}-bar average, cost {w["cost"] * 100:g}% per buy and per sell.\n')
            o.insert('end', f'Started {pt["start"]:%Y-%m-%d %H:%M}.  Prices used: {pt["bars"]:,} bars, '
                            f'{pt["first_bar"]:{fmt}} to {pt["last_bar"]:{fmt}}.\n\n')
            o.insert('end', 'Result so far: rule ')
            o.insert('end', self.p(pt['total'], sign=True), 'good' if pt['total'] > 0 else 'bad')
            o.insert('end', f' after costs  |  holding SPY over the same time {self.p(pt["hold_total"], sign=True)}  |  '
                            f'biggest drop {self.p(pt["maxdd"])}\n')
            if pt['n_closed']:
                o.insert('end', f'Closed trades: {pt["n_closed"]}, won {pt["wins"]} '
                                f'({self.p(pt["wins"] / pt["n_closed"])}), average {self.p(pt["avg"], sign=True)}\n')
            o.insert('end', '\n')
            if pt['trades']:
                o.insert('end', f'{"#":>3}  {"Bought (next bar open)":<26}{"Sold (next bar open)":<26}'
                                f'{"Bars":>5}{"Result":>11}\n', 'h')
                for i, t in enumerate(pt['trades'], 1):
                    buy = f'{t["buy_time"]:{fmt}} {t["buy_price"]:,.2f}'
                    sell = 'still open' if t['open'] else f'{t["sell_time"]:{fmt}} {t["sell_price"]:,.2f}'
                    o.insert('end', f'{i:>3}  {buy:<26}{sell:<26}{t["bars"]:>5}')
                    o.insert('end', f'{self.p(t["result"], sign=True):>11}', 'good' if t['result'] > 0 else 'bad')
                    o.insert('end', '\n')
            else:
                o.insert('end', 'No trade yet since the start.\n')
            o.insert('end', '\nWhat it means\n', 'h')
            n = pt['n_closed']
            if n < 20:
                o.insert('end', f'- Only {n} closed trade{"" if n == 1 else "s"} so far: too few to judge. '
                                'Wait for about 20 or more before deciding anything.\n', 'warn')
            elif pt['total'] > pt['hold_total'] and pt['total'] > 0:
                o.insert('end', '- So far the rule made money and did better than holding SPY. If it also passed '
                                'the backtests, you could try it with a small amount you can afford to lose.\n', 'good')
            elif pt['total'] > pt['hold_total']:
                o.insert('end', '- So far the rule lost less than holding SPY, but it still lost money.\n', 'warn')
            else:
                o.insert('end', '- So far the rule did not do better than holding SPY.\n', 'bad')
            for a, b in pt['gaps'][:3]:
                o.insert('end', f'- Prices are missing between {a:%Y-%m-%d} and {b:%Y-%m-%d} (the lab was closed too '
                                'long). Open the lab at least every few weeks so nothing is missed.\n', 'warn')
            ax.plot(pt['index'], pt['equity'], color='#1a5fb4', label='Rule (paper trading)')
            ax.plot(pt['index'], pt['hold'], color='#e66100', label='Holding SPY')
            ax.axhline(0, color='#555', linestyle='--', linewidth=1, label='Break-even')
            ax.set_title(f'Paper trading since {pt["start"]:%Y-%m-%d} (after costs)', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
            import matplotlib.dates as mdates
            loc = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            ax.legend(fontsize=8, loc='upper left')
            ax.grid(alpha=0.3)
        if w and w.get('past_paper'):
            o.insert('end', '\nEarlier paper logs (ended when the rule\'s settings changed)\n', 'h')
            for old in reversed(w['past_paper'][-10:]):
                line = (f'- SPY {TIMEFRAMES[old["tf"]]["short"]}, {rule_label(old["params"])}: '
                        f'{old["paper_start"][:10]} to {old["ended"][:10]}')
                if old['tf'] in self.prices:
                    df = self.prices[old['tf']]
                    df = df[df.index <= pd.Timestamp(old['ended'])]
                    res = paper_trading(df, old) if len(df) else None
                    if res:
                        line += (f': rule {self.p(res["total"], sign=True)}, holding SPY '
                                 f'{self.p(res["hold_total"], sign=True)}, {res["n_closed"]} closed trades')
                o.insert('end', line + '\n')
        o.insert('end', '\nResearch only. Not financial advice.\n')
        win.fig.tight_layout()
        win.canvas.draw_idle()

    def _maybe_alert(self, s):
        """Alerts once per new BUY or SELL signal of the watched rule."""
        w = self.watch
        if w is None or s['order'] not in ('buy', 'sell') or s.get('tf') != w['tf'] or s['params'] != w['params']:
            return
        key = f'{s["tf"]} {s["time"]:%Y-%m-%d %H:%M} {s["order"]}'
        if w.get('last_alert') == key:
            return                                   # already alerted for this bar
        when = f'{s["time"]:%Y-%m-%d}' if s['tf'] == '1d' else f'{s["time"]:%Y-%m-%d %H:%M}'
        w['last_alert'] = key
        w['history'] = (w.get('history', []) + [f'{s["order"].upper()} on the {when} bar, close {s["close"]:,.2f} $'])[-50:]
        save_watch(w)
        self._show_watch()
        if self.alerts_on.get():
            self._alert_popup(s, when)

    def _alert_popup(self, s, when):
        if self.alert_win is not None and self.alert_win.winfo_exists():
            self.alert_win.destroy()
        buy = s['order'] == 'buy'
        win = tk.Toplevel(self)
        win.title('SPY Trading Lab - ' + ('BUY signal' if buy else 'SELL signal'))
        win.attributes('-topmost', True)
        win.resizable(False, False)
        color = '#1e7b34' if buy else '#b3261e'
        tk.Label(win, text='BUY SPY' if buy else 'SELL SPY', font=('Segoe UI', 28, 'bold'), fg=color).pack(padx=30, pady=(16, 4))
        bar = 'day' if s['tf'] == '1d' else f'{TIMEFRAMES[s["tf"]]["short"]} bar'
        lines = [f'Signal from the {bar} of {when} (close {s["close"]:,.2f} $).',
                 f'Rule: {rule_label(s["params"])}.', '']
        if buy:
            lines += ['The rule buys at the NEXT bar\'s open:',
                      'buy now if the market is open, otherwise at the next market open.']
        else:
            lines += ['The rule sells at the NEXT bar\'s open, if you bought on the last BUY alert:',
                      'sell now if the market is open, otherwise at the next market open.']
        lines += ['', 'Place the order yourself at your broker.',
                  'Research only. Not financial advice.']
        tk.Label(win, text='\n'.join(lines), font=('Segoe UI', 11), justify='left').pack(padx=24)
        ttk.Button(win, text='OK, seen', command=win.destroy).pack(pady=14)
        win.lift()
        win.focus_force()
        self.alert_win = win
        if not self.selftest:
            threading.Thread(target=play_alert_sound, daemon=True).start()

    # ------------------------------------------------------------ self test (for checking the app)
    def _selftest_settings(self):
        self.n_gens.set(3)
        self.n_models.set(40)
        if '--neurons' in sys.argv:
            lo, hi = sys.argv[sys.argv.index('--neurons') + 1].split('-')
            self.nn_lo.set(int(lo))
            self.nn_hi.set(int(hi))
        if '--layers' in sys.argv:
            self.nn_layers.set(int(sys.argv[sys.argv.index('--layers') + 1]))
        if '--kinds' in sys.argv:
            allowed = sys.argv[sys.argv.index('--kinds') + 1].split(',')
            for k, var in self.kind_vars.items():
                var.set(k in allowed)
        if '--variation' in sys.argv:
            self.variation.set(int(sys.argv[sys.argv.index('--variation') + 1]))
        if '--hourly' in sys.argv:
            self.timeframe.set('1h')
        elif '--daily' in sys.argv:
            self.timeframe.set('1d')
        if '--history' in sys.argv:
            self.history_len.set(sys.argv[sys.argv.index('--history') + 1])
        for flag, t in (('--vol', 'vol'), ('--dir', 'dir'), ('--updown', 'updown')):
            if flag in sys.argv:
                self._set_target(t)
        if '--horizon' in sys.argv:
            self.horizon.set(sys.argv[sys.argv.index('--horizon') + 1])
            self._show_prediction_choice()
        self._sync_goal()
        for flag, g in (('--score', 'score'), ('--profit', 'profit')):
            if flag in sys.argv:
                self.goal.set(g)
        if '--decimals' in sys.argv:
            self.decimals.set(int(sys.argv[sys.argv.index('--decimals') + 1]))
        self._refresh_memory_label()

    def _start_selftest(self):
        if '--rule' in sys.argv:
            self.tabs.select(1)
            self._run_rule()
        elif '--paper' in sys.argv:
            self.tabs.select(1)
            self.after(9000, lambda: (self._open_paper(), self.after(1500, self._selftest_shot)))
        elif '--walk' in sys.argv:
            self._start(walk_forward=True)
        elif '--until' in sys.argv:
            tp = float(sys.argv[sys.argv.index('--target') + 1]) / 100 if '--target' in sys.argv else 0.0
            self._start(until_tries=int(sys.argv[sys.argv.index('--until') + 1]), profit_target=tp)
        elif '--compare-only' in sys.argv:
            self._compare()
        elif '--layout' in sys.argv:
            self.after(4000, self._selftest_shot)
        else:
            self._start()

    def _selftest_shot(self):
        """Saves the charts and texts to files (no screen capture), then closes."""
        self.update()
        base = self.selftest.replace('.png', '')
        self.fig.savefig(base + '_chart.png')
        self.rfig.savefig(base + '_rule_chart.png')
        with open(base + '_results.txt', 'w', encoding='utf-8') as fh:
            fh.write(f'STATUS: {self.status.cget("text")}\nDATA: {self.data_label.cget("text")}\n'
                     f'LIVE: {self.live_label.cget("text")}\nMEMORY: {self.mem_label.cget("text")}\n'
                     f'SIZE: {self.size_note.cget("text")}\nNEURAL NETWORK: {self.nn_note.cget("text")}\n')
            fh.write(f'LAYOUT: window needs {self.winfo_reqheight()} px high, has {self.winfo_height()} px; '
                     f'needs {self.winfo_reqwidth()} px wide, has {self.winfo_width()} px\n\n')
            fh.write(self.out.get('1.0', 'end'))
            fh.write('\n===== RULE TAB =====\n' + self.rule_out.get('1.0', 'end'))
            fh.write('\n===== SIGNAL =====\n' + self.signal_text.get('1.0', 'end'))
            fh.write('\n===== WATCH =====\n' + self.watch_label.cget('text') + '\n')
            fh.write('PAPER: ' + self.paper_label.cget('text') + '\n')
            if self.paper_win is not None and self.paper_win.winfo_exists():
                fh.write('\n===== PAPER TRADING WINDOW =====\n' + self.paper_win.text.get('1.0', 'end'))
                self.paper_win.fig.savefig(base + '_paper_chart.png')
            if self.alert_win is not None and self.alert_win.winfo_exists():
                fh.write('\n===== ALERT WINDOW =====\n' + self.alert_win.title() + '\n')
                for child in self.alert_win.winfo_children():
                    if isinstance(child, tk.Label):
                        fh.write(child.cget('text') + '\n')
        if self.compare_win is not None:
            self.compare_win.fig.savefig(base + '_compare_chart.png')
            with open(base + '_compare.txt', 'w', encoding='utf-8') as fh:
                fh.write(self.compare_win.text.get('1.0', 'end'))
        self.destroy()


if __name__ == '__main__':
    if os.path.basename(sys.executable).lower() == 'pythonw.exe':
        # The parallel workers crash without a console. Restart with the normal python.exe, minimized.
        import subprocess
        exe = os.path.join(os.path.dirname(sys.executable), 'python.exe')
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 7  # minimized
        subprocess.Popen([exe, os.path.abspath(__file__)] + sys.argv[1:],
                         creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=si)
        sys.exit(0)
    shot = sys.argv[sys.argv.index('--selftest') + 1] if '--selftest' in sys.argv else None
    SpyTradingLab(selftest=shot).mainloop()
