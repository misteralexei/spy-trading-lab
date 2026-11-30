"""
Gold Trading Lab

PRICE DATA (top of the window), three sources:
  - Spot gold (XAU/USD), 5-minute bars since 2004, from Dukascopy's free price files (favored:
    the most history). Downloaded once (about 85 MB), then only the new days and hours.
    Today's prices come from Dukascopy's hourly files, so they are up to about 1 hour behind.
  - Gold futures (GC=F), 5-minute bars from Yahoo Finance: only the last 60 days, but freshest.
  - Gold futures, hourly bars from Yahoo Finance: 2 years.
  - Yahoo downloads are added to a saved archive on the D: drive, so their history keeps growing.
  - "Use the last" chooses how much history the tabs use (1 year by default: the AI is slow on more).
  - The data is cleaned before use: unfinished bars, impossible prices and one-bar spikes are removed.
  - With "Refresh every 5 minutes" ticked, the newest prices are downloaded every 5 minutes.

TAB 1 - AI MODELS (evolution)
  - Tick the inputs, choose what to predict, the goal, and the size of the run.
  - Each generation trains many models; the best ones are kept, changed a little, and tried again.
  - The best models are saved automatically and the next run starts from them.

TAB 2 - SIMPLE RULE (buy the dip), the same method as the SPY bot:
  - Buy when the price is above its long average AND the 2-bar RSI is very low.
  - Sell when the price closes above a short average, or after a maximum number of bars.
  - Signals at the close of a bar, trades at the NEXT bar's open (no peeking ahead).
  - Learn on the first 70% of the data, choose on the next 15%, final test once on the last 15%.
  - Shows the rule's signal right now, updated with every price refresh.

Start it by double-clicking "Gold Trading Lab.bat" in this folder, or:
    python gold_trading_lab.py

Research only. Not financial advice.
"""

import glob
import json
import lzma
import math
import os
import queue
import sys
import threading
import time
import tkinter as tk
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta, timezone
from itertools import product
from tkinter import ttk

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LAB_DIR = os.path.join(HERE, 'gold_trading_lab')
MEMORY_FILE = os.environ.get('GOLD_LAB_MEMORY', os.path.join(LAB_DIR, 'saved_best_models.json'))
RESULTS_DIR = os.environ.get('GOLD_LAB_RESULTS', os.path.join(LAB_DIR, 'run_results'))
DATA_DIR = os.environ.get('GOLD_LAB_DATA', os.path.join(LAB_DIR, 'price_data'))

TICKER = 'GC=F'          # gold futures, continuous contract
NY = 'America/New_York'
THRESH = 0.002           # a "big move" is more than 0.2%
HORIZON_H = 3            # the AI predicts 3 hours ahead
COST = 0.0003            # 0.03% lost on every buy and every sell
N_ELITE = 20
N_JOBS = max(1, (os.cpu_count() or 2) - 2)
LIVE_EVERY_MS = 5 * 60 * 1000

TIMEFRAMES = {
    # full = how much Yahoo gives at most; quick = what a 5-minute refresh downloads
    'spot5m': {'label': 'Spot gold, 5-min, years of history (Dukascopy)', 'short': 'spot 5-minute', 'minutes': 5,
               'source': 'dukascopy', 'spike': 0.02},
    '5m': {'label': 'Futures, 5-min, 60 days + archive (Yahoo)', 'short': 'futures 5-minute', 'minutes': 5,
           'source': 'yahoo', 'full': '60d', 'quick': '5d', 'spike': 0.02},
    '1h': {'label': 'Futures, hourly, 2 years + archive (Yahoo)', 'short': 'futures hourly', 'minutes': 60,
           'source': 'yahoo', 'full': '730d', 'quick': '1mo', 'spike': 0.04},
}
HISTORY = {'All': None, '10 years': 3652, '5 years': 1826, '2 years': 730, '1 year': 365,
           '6 months': 182, '3 months': 91, '1 month': 30}

# Dukascopy (a Swiss bank) publishes free 1-minute spot gold (XAU/USD) prices: one small file per day.
DUKA_URL = 'https://datafeed.dukascopy.com/datafeed/XAUUSD'
DUKA_START = date(2004, 1, 1)      # Dukascopy gold starts in May 2003; it is reliable from 2004
DUKA_THREADS = 2                   # gentle: the server blocks clients that ask too fast
DUKA_HEADERS = {'User-Agent': 'Mozilla/5.0'}
DUKA_CANDLE = np.dtype([('t', '>u4'), ('o', '>u4'), ('c', '>u4'), ('l', '>u4'), ('h', '>u4'), ('v', '>f4')])
DUKA_TICK = np.dtype([('ms', '>u4'), ('ask', '>u4'), ('bid', '>u4'), ('av', '>f4'), ('bv', '>f4')])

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

# ---------------------------------------------------------------- AI inputs (all measured in clock time,
# so "last 1 hour" means 1 hour on 5-minute bars too)
INPUT_GROUPS = {
    'Price change': [
        ('ret_1', 'Change over the last 1 hour'),
        ('ret_3', 'Change over the last 3 hours'),
        ('ret_6', 'Change over the last 6 hours'),
        ('ret_12', 'Change over the last 12 hours'),
        ('ret_24', 'Change over the last 24 hours'),
        ('ma_ratio_12', 'Distance from the 12-hour average'),
        ('ma_ratio_48', 'Distance from the 48-hour average'),
        ('rsi_14', 'RSI of the last 14 bars'),
    ],
    'Volatility (how much it moves)': [
        ('abs_ret_1', 'Size of the last 1-hour move'),
        ('abs_ret_3', 'Size of the last 3-hour move'),
        ('vol_6', 'Volatility, last 6 hours'),
        ('vol_24', 'Volatility, last 24 hours'),
        ('vol_72', 'Volatility, last 72 hours'),
        ('vol_ratio', 'Short vs long volatility'),
        ('range_1', 'High-low range of the last hour'),
        ('range_avg_12', 'Average 1-hour range, 12 hours'),
    ],
    'Volume': [
        ('vol_chg_12', 'Volume change over 12 hours'),
        ('volume_rel_24', 'Volume vs its 24-hour average'),
    ],
    'Time': [
        ('hour', 'Hour of the day'),
        ('weekday', 'Day of the week'),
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
    'vol': 'Big move or quiet (next 3 hours)',
    'dir': 'Up, down or sideways (next 3 hours)',
    'updown': 'Up or down only (higher or lower in 3 hours)',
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

RANGES = {'C': (1e-3, 10), 'lr': (0.01, 0.1), 'lr_init': (1e-4, 1e-2), 'alpha': (1e-5, 1e-1),
          'n': (50, 300), 'leaves': (4, 32), 'mcs': (20, 200), 'h': (4, 64)}
LOG_SCALE = {'C', 'alpha', 'lr_init'}
INTS = {'n', 'leaves', 'mcs', 'h'}

# Simple rule (buy the dip) default settings to try
RULE_GRID = {'entry_rsi': [5, 10, 15, 20], 'exit_ma': [3, 5, 10], 'max_bars': [5, 10]}
RULE_TREND = 200
RULE_TOP = 5


def metric_of(goal):
    return {'profit': 'pnl', 'steady': 'steady'}.get(goal, 'bacc')


def mem_key(target, goal, tf='1h'):
    """Each prediction type, goal and price source has its own saved models.
    Futures hourly keeps the names used before, so the models saved earlier are still found."""
    base = target if goal == 'score' else f'{target}_{goal}'
    return base if tf == '1h' else f'{base}_{tf}'


def bars(hours, tf):
    """How many bars make this many hours."""
    return max(1, int(round(hours * 60 / TIMEFRAMES[tf]['minutes'])))


def kind_name(k):
    return KIND_NAME.get(k, k)


def inputs_text(cols):
    return ', '.join(FEAT_LABEL.get(c, c) for c in cols)


# ================================================================ price data: download, archive, cleaning
_locks = {tf: threading.RLock() for tf in TIMEFRAMES}   # one download at a time per source


def archive_path(tf):
    return os.path.join(DATA_DIR, f'gold_{tf}.csv')


def read_archive(tf):
    path = archive_path(tf)
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert(NY)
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
        raw.index = raw.index.tz_localize('UTC')
    raw.index = raw.index.tz_convert(NY)
    return raw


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
    end = df.index + pd.Timedelta(minutes=TIMEFRAMES[tf]['minutes'])
    unfinished = end > pd.Timestamp.now(tz=NY)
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
                raise RuntimeError(f'Could not download gold prices and nothing is saved yet ({e}).')
            err, merged = f'{type(e).__name__}: {e}', old
        clean, rep = clean_bars(merged, tf)
        if len(clean) < 1500:
            raise RuntimeError(f'Only {len(clean)} clean {TIMEFRAMES[tf]["short"]} bars: not enough to work with.')
        os.makedirs(DATA_DIR, exist_ok=True)
        tmp = archive_path(tf) + '.tmp'
        clean.to_csv(tmp)
        os.replace(tmp, archive_path(tf))
        return clean, rep, live, err


def data_summary(df, rep, tf, err=''):
    d0, d1 = df.index[0], df.index[-1]
    days = (d1 - d0).days
    txt = (f'{len(df):,} clean {TIMEFRAMES[tf]["short"]} bars, {d0:%Y-%m-%d} to {d1:%Y-%m-%d %H:%M} '
           f'New York time ({days} days, saved archive grows with every refresh). '
           f'Removed: {rep["unfinished"]} unfinished bar, {rep["bad prices"]} bad prices, {rep["spikes"]} spikes.')
    if err:
        txt += f'  Download problem, using what is saved: {err}'
    return txt


# ---------------------------------------------------------------- Dukascopy spot gold (years of history)
def duka_dir():
    return os.path.join(DATA_DIR, 'spot_gold_dukascopy')


def duka_fetch(path):
    """One file from Dukascopy. b'' means the file does not exist (holiday, or not published yet)."""
    url = f'{DUKA_URL}/{path}'
    last = None
    for attempt in range(3):
        time.sleep(0.25)                # be polite between files
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=DUKA_HEADERS), timeout=15) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return b''
            last = e
        except Exception as e:
            last = e
        time.sleep(2 + 3 * attempt)     # the server asks us to slow down sometimes (error 503)
    raise RuntimeError(f'{path}: {last}')


def to_5m(minutes):
    """1-minute bars (or ticks already turned into minutes) -> 5-minute bars."""
    if minutes is None or minutes.empty:
        return None
    return (minutes.resample('5min', label='left', closed='left')
            .agg({'Open': 'first', 'High': 'max', 'Low': 'min', 'Close': 'last', 'Volume': 'sum'})
            .dropna(subset=['Open']))


def duka_day(d):
    """One UTC day of 1-minute spot gold candles -> 5-minute bars (minutes with no trading are skipped)."""
    raw = duka_fetch(f'{d.year}/{d.month - 1:02d}/{d.day:02d}/BID_candles_min_1.bi5')
    if not raw:
        return None
    a = np.frombuffer(lzma.decompress(raw), dtype=DUKA_CANDLE)
    a = a[a['v'] > 0]
    if len(a) == 0:
        return None
    idx = pd.Timestamp(d, tz='UTC') + pd.to_timedelta(a['t'].astype(np.int64), unit='s')
    m = pd.DataFrame({'Open': a['o'] / 1000, 'High': a['h'] / 1000, 'Low': a['l'] / 1000,
                      'Close': a['c'] / 1000, 'Volume': a['v'].astype(float)}, index=idx)
    return to_5m(m)


def duka_hour(d, hour):
    """One UTC hour of spot gold ticks (used for today, before the day file exists) -> 5-minute bars."""
    raw = duka_fetch(f'{d.year}/{d.month - 1:02d}/{d.day:02d}/{hour:02d}h_ticks.bi5')
    if not raw:
        return None
    a = np.frombuffer(lzma.decompress(raw), dtype=DUKA_TICK)
    if len(a) == 0:
        return None
    idx = pd.Timestamp(d, tz='UTC') + pd.Timedelta(hours=hour) + pd.to_timedelta(a['ms'].astype(np.int64), unit='ms')
    price = pd.Series(a['bid'] / 1000, index=idx)
    m = price.resample('1min').ohlc().rename(columns=str.capitalize)
    m['Volume'] = pd.Series(a['bv'].astype(float), index=idx).resample('1min').sum()
    return to_5m(m.dropna(subset=['Open']))


def _safe(fn, *args):
    try:
        return fn(*args), ''
    except Exception as e:
        return None, str(e)


def duka_update(progress=None):
    """Downloads every missing day since DUKA_START (only once; months are saved as they finish),
    then today's finished hours. Returns the same as update_archive."""
    tf = 'spot5m'
    with _locks[tf]:
        folder = duka_dir()
        os.makedirs(folder, exist_ok=True)
        status_path = os.path.join(folder, 'download_status.json')
        try:
            with open(status_path, encoding='utf-8') as fh:
                status = json.load(fh)
        except (OSError, ValueError):
            status = {}
        complete = set(status.get('complete_months', []))
        days_done = status.get('days_done', {})
        now = datetime.now(timezone.utc)
        today = now.date()

        months, y, m = [], DUKA_START.year, DUKA_START.month
        while (y, m) <= (today.year, today.month):
            months.append((y, m))
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)

        def month_days(y, m):
            d = date(y, m, 1)
            out = []
            while d.month == m and d < today:
                if d.weekday() != 5 and d >= DUKA_START:        # no gold trading on Saturdays
                    out.append(d)
                d += timedelta(days=1)
            return out

        todo = [(y, m) for y, m in months if f'{y}-{m:02d}' not in complete]
        plan = {(y, m): [d for d in month_days(y, m) if f'{d.day:02d}' not in days_done.get(f'{y}-{m:02d}', [])]
                for y, m in todo}
        total = sum(len(v) for v in plan.values())
        done, errors, gave_up = 0, [], False
        with ThreadPoolExecutor(DUKA_THREADS) as ex:
            for (y, m), days in plan.items():
                if gave_up:
                    break
                key = f'{y}-{m:02d}'
                path = os.path.join(folder, f'XAUUSD_5m_{key}.pkl')
                if days:
                    results = list(ex.map(lambda d: _safe(duka_day, d), days))
                    frames = [df for df, e in results if df is not None]
                    bad = [e for _, e in results if e]
                    errors += bad
                    if os.path.exists(path):
                        frames.insert(0, pd.read_pickle(path))
                    if frames:
                        month = pd.concat(frames)
                        month = month[~month.index.duplicated(keep='last')].sort_index()
                        month.to_pickle(path + '.tmp')
                        os.replace(path + '.tmp', path)
                    ok_days = [f'{d.day:02d}' for d, (_, e) in zip(days, results) if not e]
                    days_done[key] = sorted(set(days_done.get(key, [])) | set(ok_days))
                    done += len(days)
                    # Most of a month failed: the server is not answering. Stop now, continue next time.
                    gave_up = len(bad) >= max(3, len(days) // 2)
                last_day = (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))
                if last_day < today and len(days_done.get(key, [])) >= len(month_days(y, m)):
                    complete.add(key)
                    days_done.pop(key, None)
                status = {'complete_months': sorted(complete), 'days_done': days_done}
                with open(status_path + '.tmp', 'w', encoding='utf-8') as fh:
                    json.dump(status, fh)
                os.replace(status_path + '.tmp', status_path)
                if progress and days:
                    progress(f'Downloading spot gold history from Dukascopy: {done:,} of {total:,} days '
                             f'(now {key}). Saved as it goes, so it can be stopped and continued later.')

        # Today: the day file is published after the day ends, so use the finished hours' tick files.
        today_path = os.path.join(folder, 'today.pkl')
        cached = pd.read_pickle(today_path) if os.path.exists(today_path) else None
        if cached is not None and (cached.empty or cached.attrs.get('day') != str(today)):
            cached = None
        have = set(cached.attrs.get('hours', [])) if cached is not None else set()
        hours = [h for h in range(now.hour) if h not in have]
        frames = [cached] if cached is not None else []
        if today.weekday() != 5 and not gave_up:
            for h in hours:
                df, e = _safe(duka_hour, today, h)
                if e:
                    break
                if df is not None:
                    frames.append(df)
                    have.add(h)
                elif h < now.hour - 2:      # an old hour with no file = no trading; a recent one may come later
                    have.add(h)
        today_bars = pd.concat(frames) if frames else pd.DataFrame(columns=['Open', 'High', 'Low', 'Close', 'Volume'])
        today_bars.attrs = {'day': str(today), 'hours': sorted(have)}
        today_bars.to_pickle(today_path)

        parts = [pd.read_pickle(p) for p in sorted(glob.glob(os.path.join(folder, 'XAUUSD_5m_*.pkl')))]
        if len(today_bars):
            parts.append(today_bars)
        if not parts:
            raise RuntimeError('Dukascopy is not answering and no spot gold history is saved yet. '
                               'Try again later, or use a Yahoo futures source meanwhile.')
        allbars = pd.concat(parts)
        allbars.index = pd.DatetimeIndex(allbars.index).tz_convert(NY)
        clean, rep = clean_bars(allbars, tf)
        if len(clean) < 1500:
            raise RuntimeError(f'Only {len(clean)} spot gold bars saved so far (Dukascopy stopped answering). '
                               'It will continue at the next refresh.')
        live = (clean.index[-1], float(clean['Close'].iloc[-1]))
        err = ''
        if gave_up:
            err = (f'Dukascopy stopped answering after {done:,} of {total:,} days. What was downloaded is saved; '
                   'the rest continues at the next refresh')
        elif errors:
            err = f'{len(errors)} day(s) could not be downloaded and will be tried again next time'
        return clean, rep, live, err


# ================================================================ AI data (inputs and answers)
def event_times(dates, hhmm):
    return pd.DatetimeIndex(pd.to_datetime([f'{d} {hhmm}' for d in dates])).tz_localize(NY).as_unit('ns')


def build_data(df, tf):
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

    fwd = c.shift(-k(HORIZON_H)) / c - 1
    y_vol = (fwd.abs() > THRESH).astype(float).where(fwd.notna())
    y_dir = pd.Series(np.select([fwd > THRESH, fwd < -THRESH], [2, 0], default=1),
                      index=df.index).astype(float).where(fwd.notna())
    y_updown = (fwd > 0).astype(float).where(fwd.notna())
    return (f.assign(y_vol=y_vol, y_dir=y_dir, y_updown=y_updown, move=fwd.abs(), nb=c.pct_change().shift(-1))
            .replace([np.inf, -np.inf], np.nan).dropna())


def split(data, gap):
    """Learning 70%, choosing 15%, final test 15%, in time order, with a gap so answers never overlap."""
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    return data.iloc[:i1 - gap], data.iloc[i1:i2 - gap], data.iloc[i2:]


# ================================================================ AI models
def random_genome(rng, n_feats):
    mask = [bool(x) for x in (rng.random(n_feats) < 0.5)]
    if not any(mask):
        mask[int(rng.integers(n_feats))] = True
    g = {'kind': str(rng.choice(['logit', 'lgbm', 'mlp'])), 'mask': mask}
    for key, (lo, hi) in RANGES.items():
        if key in INTS:
            g[key] = int(rng.integers(lo, hi + 1))
        elif key in LOG_SCALE:
            g[key] = float(math.exp(rng.uniform(math.log(lo), math.log(hi))))
        else:
            g[key] = float(rng.uniform(lo, hi))
    return g


def mutate(rng, parent, n_feats):
    g = {'kind': parent['kind'], 'mask': list(parent['mask'])}
    for key, (lo, hi) in RANGES.items():
        v = parent[key]
        if rng.random() < 0.5:
            v = min(max(v * math.exp(rng.normal(0, 0.2)), lo), hi)
            v = int(round(v)) if key in INTS else float(v)
        g[key] = v
    for i in range(n_feats):
        if rng.random() < 0.06:
            g['mask'][i] = not g['mask'][i]
    if not any(g['mask']):
        g['mask'][int(rng.integers(n_feats))] = True
    if rng.random() < 0.05:
        g['kind'] = str(rng.choice(['logit', 'lgbm', 'mlp']))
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
                         MLPClassifier(hidden_layer_sizes=(g['h'],), alpha=g['alpha'],
                                       learning_rate_init=g['lr_init'], max_iter=100,
                                       early_stopping=True, random_state=0))


def pnl_of(pos, df):
    """Total profit after costs, and the profit of each of N_BLOCKS equal time blocks."""
    pos = pd.Series(pos, index=df.index)
    turnover = pos.diff().abs().fillna(pos.abs())
    per_bar = (pos * df['nb'] - COST * turnover).values
    blocks = [float(b.sum()) for b in np.array_split(per_bar, N_BLOCKS)]
    return {'pnl': float(per_bar.sum()), 'steady': min(blocks), 'blocks': blocks}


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


def baselines(fit_df, df, target):
    out = {}
    hour_rate = fit_df.groupby('hour')['y'].mean()
    if target == 'vol':
        out['Always BIG'] = score(np.ones(len(df)), df, target)
        out['Last 3 hours moved > 0.2%'] = score((df['abs_ret_3'] > THRESH).values, df, target)
        hour_rule = (df['hour'].map(hour_rate).fillna(0) > 0.5).values
        out['Usually-busy hour of day'] = score(hour_rule, df, target)
        out['Usually-busy hour OR news coming'] = score(hour_rule | (df['event_next_3h'].values == 1), df, target)
    elif target == 'dir':
        out['Always SIDEWAYS (never trade)'] = score(np.ones(len(df)), df, target)
        out['Always UP'] = score(np.full(len(df), 2), df, target)
        out['Repeat last 3 hours direction'] = score(
            np.select([df['ret_3'] > THRESH, df['ret_3'] < -THRESH], [2, 0], default=1), df, target)
    else:
        out['Always UP (buy and hold)'] = score(np.ones(len(df)), df, target)
        out['Repeat last 3 hours direction'] = score((df['ret_3'] > 0).values, df, target)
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
def run_search(data, tf, target, feats, n_gens, n_per_gen, send, stop, seeds=(), goal='score'):
    from joblib import Parallel, delayed
    mk, key = metric_of(goal), mem_key(target, goal, tf)
    rng = np.random.default_rng(int(time.time()) % 100000)
    d = data.assign(y=data[f'y_{target}'])
    train, val, test = split(d, bars(HORIZON_H, tf))
    send(('info', f'{TIMEFRAMES[tf]["short"].capitalize()} bars - learning: {len(train):,}  |  '
                  f'choosing: {len(val):,}  |  final test: {len(test):,} '
                  f'({test.index[0].date()} to {test.index[-1].date()})'))
    seeds = list(seeds)[:n_per_gen]
    elites, history, t0, done_total = [], [], time.time(), 0
    total = n_gens * n_per_gen
    with Parallel(n_jobs=N_JOBS, return_as='generator') as par:
        for gen in range(1, n_gens + 1):
            if gen == 1:
                new = seeds + [random_genome(rng, len(feats)) for _ in range(n_per_gen - len(seeds))]
            else:
                new = [mutate(rng, elites[int(rng.integers(len(elites)))][1], len(feats)) for _ in range(n_per_gen)]
            scored = []
            for i, (g, res) in enumerate(zip(new, par(delayed(evaluate)(g, feats, target, train, val) for g in new))):
                if stop.is_set():
                    send(('stopped', gen - 1, key, pack_elites(elites, feats), not seeds))
                    return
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
        'target': target, 'goal': goal, 'timeframe': tf, 'memory_key': key,
        'generations': n_gens, 'models_per_generation': n_per_gen,
        'inputs_allowed': feats, 'history': history,
        'champion': {k: v for k, v in champ_g.items() if k != 'mask'} | {'inputs': champ_r['inputs']},
        'validation': champ_r, 'test': test_res, 'test_without_news': test_no_news,
        'baselines_test': baselines(fit_all, test, target),
        'test_period': f'{test.index[0].date()} to {test.index[-1].date()}',
        'minutes': round((time.time() - t0) / 60, 1),
        'started_from_memory': len(seeds),
        'elites': pack_elites(elites, feats),
    }
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    path = os.path.join(RESULTS_DIR, f'{stamp}_{key}.json')
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(result, fh, indent=2, default=str)
    result['saved_to'] = path
    send(('done', result))


def saved_to_full_genome(s):
    feats = list(s['inputs'])
    g = {k: v for k, v in s.items() if k not in ('inputs', 'selection_score', 'saved')}
    g['mask'] = [True] * len(feats)
    return g, feats


def compare_models(data, tf, target, mem_entry, goal='score'):
    mk = metric_of(goal)
    d = data.assign(y=data[f'y_{target}'])
    train, val, test = split(d, bars(HORIZON_H, tf))
    fit_all = pd.concat([train, val])
    out = {'target': target, 'goal': goal, 'timeframe': tf,
           'test_period': f'{test.index[0].date()} to {test.index[-1].date()}',
           'runs': mem_entry.get('runs'), 'generations': mem_entry.get('generations'), 'models': {}}
    for name, s in [('First', mem_entry['original']), ('Latest', mem_entry['models'][0])]:
        g, feats = saved_to_full_genome(s)
        out['models'][name] = {'kind': g['kind'], 'inputs': feats, 'saved': s.get('saved', mem_entry.get('updated')),
                               'val': evaluate(g, feats, target, train, val),
                               'test': evaluate(g, feats, target, fit_all, test)}
    bv, bt = baselines(train, val, target), baselines(fit_all, test, target)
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


def rule_signal(a, params, cost):
    """What the rule says on the newest finished bar."""
    _, inpos, trades, order = rule_backtest(a, **params, cost=cost)
    i = len(a['close']) - 1
    out = {'time': a['index'][i], 'close': float(a['close'][i]), 'trend': float(a['trend'][i]),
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
    span = {k: f'{idx[lo]:%Y-%m-%d %H:%M} to {idx[hi - 1]:%Y-%m-%d %H:%M}' for k, (lo, hi) in periods.items()}
    result = {'tf': tf, 'grid': grid, 'trend_len': trend_len, 'cost': cost, 'n_combos': len(combos),
              'learn_top': top, 'choose': choose, 'chosen': chosen, 'test': test, 'buy_hold': bh,
              'spans': span, 'test_index': idx[i2:n], 'signal': rule_signal(a, chosen, cost)}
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


# ================================================================ the window
class GoldTradingLab(tk.Tk):
    def __init__(self, selftest=None):
        super().__init__()
        self.title('Gold Trading Lab')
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
        self.error_text = ''
        self.compare_win = None
        self.last_compare = None
        self.rule_result = None
        self.rule_signal = None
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
        top = ttk.LabelFrame(self, text='Gold price data', padding=(8, 2))
        top.pack(fill='x', padx=10, pady=(8, 0))
        r1 = ttk.Frame(top)
        r1.pack(fill='x')
        # Spot gold once its history is saved; until then the futures 5-minute bars (ready in seconds).
        have_spot = len(glob.glob(os.path.join(duka_dir(), 'XAUUSD_5m_*.pkl'))) >= 12
        self.timeframe = tk.StringVar(value='spot5m' if have_spot else '5m')
        for key, cfg in TIMEFRAMES.items():
            ttk.Radiobutton(r1, text=cfg['label'], value=key, variable=self.timeframe,
                            command=self._on_tf_change).pack(side='left', padx=(0, 10))
        self.history_len = tk.StringVar(value='1 year')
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
        for key, label in TARGETS.items():
            ttk.Radiobutton(left, text=label, value=key, variable=self.target,
                            command=self._on_target_change).pack(anchor='w', padx=8)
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
        self.size_note = ttk.Label(left, text='', foreground='#555')
        self.size_note.pack(anchor='w', padx=8)
        self.n_gens.trace_add('write', lambda *_: self._update_note())
        self.n_models.trace_add('write', lambda *_: self._update_note())

        head = ttk.Frame(left)
        head.pack(anchor='w', fill='x', pady=(8, 0))
        ttk.Label(head, text='3. Inputs the AI may use', style='Head.TLabel').pack(side='left')
        ttk.Button(head, text='None', width=6, command=lambda: self._set_all(False)).pack(side='right')
        ttk.Button(head, text='All', width=5, command=lambda: self._set_all(True)).pack(side='right', padx=4)
        self.checks = {}
        box = ttk.Frame(left)
        box.pack(anchor='w', fill='x')
        cols = [ttk.Frame(box), ttk.Frame(box)]
        cols[0].grid(row=0, column=0, sticky='n')
        cols[1].grid(row=0, column=1, sticky='n', padx=(10, 0))
        place = {'Price change': 0, 'Volume': 0, 'Time': 0}
        for group, items in INPUT_GROUPS.items():
            lf = ttk.LabelFrame(cols[place.get(group, 1)], text=group, padding=(6, 0))
            lf.pack(anchor='w', fill='x', pady=2)
            for key, label in items:
                var = tk.BooleanVar(value=True)
                ttk.Checkbutton(lf, text=label, variable=var, command=self._update_note).pack(anchor='w')
                self.checks[key] = var

        btns = ttk.Frame(left)
        btns.pack(anchor='w', fill='x', pady=(10, 0))
        self.start_btn = ttk.Button(btns, text='Start', style='Big.TButton', command=self._start)
        self.start_btn.pack(side='left')
        self.stop_btn = ttk.Button(btns, text='Stop', command=self._stop, state='disabled')
        self.stop_btn.pack(side='left', padx=8)

        mem = ttk.LabelFrame(left, text='Saved best models (saved automatically after each run)', padding=6)
        mem.pack(anchor='w', fill='x', pady=(10, 0))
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
        self.signal_text = tk.Text(sig, wrap='word', font=('Segoe UI', 10), height=9, width=52,
                                   relief='flat', background=self.cget('background'))
        self.signal_text.pack(fill='x')
        self.signal_text.tag_configure('big', font=('Segoe UI', 12, 'bold'))
        self.signal_text.tag_configure('good', foreground='#1e7b34')
        self.signal_text.tag_configure('bad', foreground='#b3261e')
        self._show_signal()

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
        try:
            total = int(self.n_gens.get()) * int(self.n_models.get())
        except (tk.TclError, ValueError):
            return
        n_in = sum(v.get() for v in self.checks.values()) if hasattr(self, 'checks') else 0
        # About 0.5 min per 1,000 models on 13,000 bars, growing with the number of bars.
        df = self.prices.get(self.tf()) if hasattr(self, 'prices') else None
        n_bars = 13000
        if df is not None:
            days = HISTORY.get(self.history_len.get())
            n_bars = len(df) if not days else int((df.index >= df.index[-1] - pd.Timedelta(days=days)).sum())
        mins = total / 1000 * 0.5 * max(n_bars, 2000) / 13000
        when = f'{mins / 60:.1f} hours' if mins >= 90 else f'{max(1, round(mins))} min'
        self.size_note.configure(text=f'{total:,} models  |  {n_in} inputs  |  {n_bars:,} bars  |  about {when}')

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
        return mem_key(self.target.get(), self._goal(), self.tf())

    def _on_goal_change(self):
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _on_target_change(self):
        self._sync_goal()
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _on_tf_change(self):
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
        if TIMEFRAMES[tf]['source'] == 'dukascopy':
            df, rep, live, err = duka_update(lambda text: self.q.put(('progress', tf, text)))
        else:
            period = TIMEFRAMES[tf]['quick'] if (quick and tf in self.full_loaded) else TIMEFRAMES[tf]['full']
            df, rep, live, err = update_archive(tf, period)
            if period == TIMEFRAMES[tf]['full']:
                self.full_loaded.add(tf)
        self.prices[tf] = df
        for k in [k for k in list(self.built) if k[0] == tf]:
            self.built.pop(k, None)       # the AI inputs are rebuilt from the new bars at the next Start
        self.q.put(('data', tf, data_summary(df, rep, tf, err), live, datetime.now()))
        if self.rule_result is not None and self.rule_result['tf'] == tf:
            rr = self.rule_result
            a = rule_arrays(df, {'exit_ma': [rr['chosen']['exit_ma']]}, rr['trend_len'])
            self.q.put(('signal', rule_signal(a, rr['chosen'], rr['cost'])))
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

    def _get_built(self, tf, hist):
        key = (tf, hist)
        if key not in self.built:
            self.q.put(('info', f'Preparing the AI inputs from the {TIMEFRAMES[tf]["short"]} bars ({hist})...'))
            self.built[key] = build_data(self._view(tf, hist), tf)
        return self.built[key]

    def _on_history_change(self):
        self._update_note()
        self.rule_note.configure(text=f'Will use the last {self.history_len.get()} of data.', foreground='#555')

    def _refresh_prices(self, first=False):
        """Each price source downloads in its own background thread, so a slow source never blocks another."""
        self._schedule_live()
        tf = self.tf()
        w = self.live_workers.get(tf)
        if w is not None and w.is_alive():
            return                       # this source is still downloading
        self.data_label.configure(text=f'Downloading the newest {TIMEFRAMES[tf]["short"]} gold prices...',
                                  foreground='#1a5fb4')

        def work():
            try:
                self._load_prices(tf, quick=not first)
            except Exception as e:
                self.q.put(('data_error', tf, f'{type(e).__name__}: {e}'))
        self.live_workers[tf] = threading.Thread(target=work, daemon=True)
        self.live_workers[tf].start()

    def _schedule_live(self):
        if self.live_job is not None:
            self.after_cancel(self.live_job)
            self.live_job = None
        if self.auto_refresh.get() and not (self.selftest and '--live' not in sys.argv):
            self.live_job = self.after(LIVE_EVERY_MS, self._refresh_prices)

    # ------------------------------------------------------------ saved models
    def _refresh_memory_label(self):
        if not hasattr(self, 'mem_label'):
            return
        t, goal, tf = self.target.get(), self._goal(), self.tf()
        m = load_memory().get(self._key())
        name = f'{SHORT_NAME[t]}, goal {GOAL_NAME[goal]}, {TIMEFRAMES[tf]["short"]} bars'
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
                                   'The old file is kept as a backup in the gold_trading_lab folder.'):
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
        self.rule_btn.configure(state=state)
        self.stop_btn.configure(state='disabled')
        self.reset_btn.configure(state=state)
        self.compare_btn.configure(state='disabled')
        if not busy:
            self._refresh_memory_label()

    def _start(self):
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
        seeds = unpack_saved(load_memory().get(mem_key(target, goal, tf), {}).get('models', []), feats)
        self.run_info = (target, feats, n_gens, n_models, goal, tf)
        self.history, self.last_result, self.error_text = [], None, ''
        self.seed_note = (f'Starting from {len(seeds)} saved models from earlier runs '
                          f'(plus {max(0, n_models - len(seeds))} new random ones).' if seeds else '')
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
                run_search(self._get_built(tf, hist), tf, target, feats, n_gens, n_models, self.q.put, self.stop,
                           seeds, goal)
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
                    what = 'Spot gold' if TIMEFRAMES[tf]['source'] == 'dukascopy' else 'Gold futures'
                    self.live_label.configure(text=f'{what} {price:,.2f} $ at {t:%a %H:%M} New York '
                                                   f'(checked {when:%H:%M:%S})')
            self._update_note()
        elif kind == 'progress':
            if msg[1] == self.tf():
                self.data_label.configure(text=msg[2], foreground='#1a5fb4')
        elif kind == 'data_error':
            if msg[1] == self.tf():
                self.data_label.configure(text=f'Price download problem: {msg[2]}', foreground='#b3261e')
        elif kind == 'signal':
            self.rule_signal = msg[1]
            self._show_signal()
        elif kind == 'model':
            _, gen, i, n, done, total, eta = msg
            self.model_bar.configure(value=i)
            self.model_label.configure(text=f'Models in generation {gen}: {i} of {n}')
            m, s = divmod(int(eta), 60)
            self.status.configure(text=f'Running... {done:,} of {total:,} models done  |  about {m} min {s:02d} s left',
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
        for h in self.history:
            prof = h.get('goal') in MONEY_GOALS
            what = {'profit': 'profit', 'steady': 'worst-third profit'}.get(h.get('goal'), 'score')
            o.insert('end', f'Generation {h["gen"]:>3}: best {what} {self.p(h["best"], sign=prof)} | '
                            f'median {self.p(h["median"], sign=prof)} '
                            f'| best: {kind_name(h["best_kind"])} with {h["best_inputs"]} inputs\n')
        if self.last_result:
            self._write_result(self.last_result)
        if self.error_text:
            o.insert('end', f'\nERROR: {self.error_text}\n', 'bad')
        o.see('end')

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
        o.insert('end', f'Prediction: {SHORT_NAME[t]}   |   chance level: {self.p(CHANCE[t])}   |   '
                        f'run time: {r["minutes"]} min\n\n')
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
        target, goal, key, tf = self.target.get(), self._goal(), self._key(), self.tf()
        hist = self.history_len.get()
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
                self.q.put(('compare', compare_models(self._get_built(tf, hist), tf, target, entry, goal)))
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
        self._rule_row(o, 'Buy and hold gold', r['buy_hold'])
        t, bh = r['test'], r['buy_hold']
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', 'Return = total over the period after costs.  Sharpe = return per unit of risk, per year '
                        '(higher is better).  Worst = biggest fall from a peak.  InMkt = share of bars holding gold.\n')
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
            ax.plot(idx, r['buy_hold']['equity'] - 1, color='#e66100', label='Buy and hold gold')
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
            t.insert('end', f'Bar {s["time"]:%Y-%m-%d %H:%M} New York, settings {rule_label(p)}\n')
            t.insert('end', f'Close: {s["close"]:,.2f}\n')
            t.insert('end', f'Long average: {s["trend"]:,.2f}  ->  ')
            t.insert('end', 'uptrend\n' if up else 'NOT an uptrend\n', 'good' if up else 'bad')
            t.insert('end', f'RSI(2): {s["rsi2"]:.1f}  (buy needs below {p["entry_rsi"]})\n\n')
            if s['in_trade']:
                msg = (f'IN A TRADE since {s["entry_time"]:%m-%d %H:%M}, {s["held"]} bar(s), '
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

    # ------------------------------------------------------------ self test (for checking the app)
    def _selftest_settings(self):
        self.n_gens.set(3)
        self.n_models.set(40)
        if '--hourly' in sys.argv:
            self.timeframe.set('1h')
        elif '--futures5' in sys.argv:
            self.timeframe.set('5m')
        if '--history' in sys.argv:
            self.history_len.set(sys.argv[sys.argv.index('--history') + 1])
        for flag, t in (('--vol', 'vol'), ('--dir', 'dir'), ('--updown', 'updown')):
            if flag in sys.argv:
                self.target.set(t)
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
                     f'LIVE: {self.live_label.cget("text")}\nMEMORY: {self.mem_label.cget("text")}\n')
            fh.write(f'LAYOUT: window needs {self.winfo_reqheight()} px high, has {self.winfo_height()} px; '
                     f'needs {self.winfo_reqwidth()} px wide, has {self.winfo_width()} px\n\n')
            fh.write(self.out.get('1.0', 'end'))
            fh.write('\n===== RULE TAB =====\n' + self.rule_out.get('1.0', 'end'))
            fh.write('\n===== SIGNAL =====\n' + self.signal_text.get('1.0', 'end'))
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
    GoldTradingLab(selftest=shot).mainloop()
