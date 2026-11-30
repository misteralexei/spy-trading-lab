"""
Gold Lab: a window for running the gold evolution search.

  - tick the inputs the models may use
  - choose what to predict, how many generations, and how many models per generation
  - choose the goal: steady profit (default: profit in the worst third of the hours),
    most profit after costs, or most correct guesses
  - choose how many decimals the percentages show (1 to 5)
  - watch the progress bars and the chart while it runs
  - read the final test results, compared with simple rules
  - the best models are saved automatically and the next run starts from them
  - "Compare original vs latest" re-tests the first model of the chain against the latest one

Start it by double-clicking "Gold Lab.bat" in this folder, or:
    python gold_lab.py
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
from tkinter import ttk

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
NY = 'America/New_York'
THRESH = 0.002     # 0.2% move
HORIZON = 3        # hours ahead
COST = 0.0003
N_ELITE = 20
N_JOBS = max(1, (os.cpu_count() or 2) - 2)
MEMORY_FILE = os.environ.get('GOLD_LAB_MEMORY', os.path.join(HERE, 'gold_lab_memory.json'))
RESULTS_DIR = os.environ.get('GOLD_LAB_RESULTS', os.path.join(HERE, 'gold_lab_results'))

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

# ---------------------------------------------------------------- inputs shown as checkboxes
INPUT_GROUPS = {
    'Price change': [
        ('ret_1', 'Change over the last 1 hour'),
        ('ret_3', 'Change over the last 3 hours'),
        ('ret_6', 'Change over the last 6 hours'),
        ('ret_12', 'Change over the last 12 hours'),
        ('ret_24', 'Change over the last 24 hours'),
        ('ma_ratio_12', 'Distance from the 12-hour average'),
        ('ma_ratio_48', 'Distance from the 48-hour average'),
        ('rsi_14', 'RSI (overbought / oversold)'),
    ],
    'Volatility (how much it moves)': [
        ('abs_ret_1', 'Size of the last 1-hour move'),
        ('abs_ret_3', 'Size of the last 3-hour move'),
        ('vol_6', 'Volatility, last 6 hours'),
        ('vol_24', 'Volatility, last 24 hours'),
        ('vol_72', 'Volatility, last 72 hours'),
        ('vol_ratio', 'Short vs long volatility'),
        ('range_1', 'High-low range of the last hour'),
        ('range_avg_12', 'Average high-low range, 12 hours'),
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
NEWS_FEATS = [k for k, _ in INPUT_GROUPS['News (Fed, inflation, jobs releases)']]

TARGETS = {
    'vol': 'Big move or quiet (next 3 hours)',
    'dir': 'Up, down or sideways (next 3 hours)',
    'updown': 'Up or down only (price higher or lower in 3 hours)',
}
SHORT_NAME = {'vol': 'Big move or quiet', 'dir': 'Up, down or sideways', 'updown': 'Up or down only'}
CHANCE = {'vol': 0.5, 'dir': 1 / 3, 'updown': 0.5}

# What the evolution tries to make as high as possible.
GOALS = {
    'profit': 'Most profit (after costs)',
    'steady': 'Steady profit (every third)',
    'score': 'Most correct guesses',
}
GOAL_NAME = {'profit': 'profit', 'steady': 'steady profit', 'score': 'correct guesses'}
MONEY_GOALS = ('profit', 'steady')
# Steady profit = the profit of the WORST of 3 equal time blocks. A model that only got lucky on a few
# big hours makes money in one block and loses in the others, so it scores badly.
N_BLOCKS = 3


def metric_of(goal):
    return {'profit': 'pnl', 'steady': 'steady'}.get(goal, 'bacc')


def mem_key(target, goal):
    """Each prediction type and goal has its own memory (the old score memory keeps its old name)."""
    return target if goal == 'score' else f'{target}_{goal}'

RANGES = {'C': (1e-3, 10), 'lr': (0.01, 0.1), 'lr_init': (1e-4, 1e-2), 'alpha': (1e-5, 1e-1),
          'n': (50, 300), 'leaves': (4, 32), 'mcs': (20, 200), 'h': (4, 64)}
LOG_SCALE = {'C', 'alpha', 'lr_init'}
INTS = {'n', 'leaves', 'mcs', 'h'}


# ================================================================ data
def event_times(dates, hhmm):
    return pd.DatetimeIndex(pd.to_datetime([f'{d} {hhmm}' for d in dates])).tz_localize(NY).as_unit('ns')


def load_hourly():
    import yfinance as yf
    raw = yf.download('GC=F', period='730d', interval='1h', auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    if len(raw) < 1000:
        raise RuntimeError('Could not download enough hourly gold data. Check the internet connection.')
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize('UTC')
    raw.index = raw.index.tz_convert(NY)
    return raw


def build_data(df):
    c, h, lo, v = df['Close'], df['High'], df['Low'], df['Volume']
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in [1, 3, 6, 12, 24]:
        f[f'ret_{n}'] = c.pct_change(n)
    f['abs_ret_1'] = r.abs()
    f['abs_ret_3'] = c.pct_change(3).abs()
    for n in [6, 24, 72]:
        f[f'vol_{n}'] = r.rolling(n).std()
    f['vol_ratio'] = f['vol_6'] / f['vol_72']
    hl = (h - lo) / c
    f['range_1'] = hl
    f['range_avg_12'] = hl.rolling(12).mean()
    for n in [12, 48]:
        f[f'ma_ratio_{n}'] = c / c.rolling(n).mean() - 1
    d = c.diff()
    g = d.clip(lower=0).rolling(14).mean()
    l = (-d.clip(upper=0)).rolling(14).mean()
    f['rsi_14'] = 100 - 100 / (1 + g / l)
    f['vol_chg_12'] = v.pct_change(12)
    f['volume_rel_24'] = v / v.rolling(24).mean()
    f['hour'] = df.index.hour
    f['weekday'] = df.index.day_of_week

    # News: each bar's close (bar start + 1 hour) is the moment the decision is made.
    hour_ns = 3_600_000_000_000
    tv = (df.index + pd.Timedelta(hours=1)).as_unit('ns').asi8
    events = {'fomc': event_times(FOMC, '14:00'), 'cpi': event_times(CPI, '08:30'),
              'nfp': event_times(NFP, '08:30')}
    ev = events['fomc'].append(events['cpi']).append(events['nfp']).sort_values().asi8
    k = np.searchsorted(ev, tv, side='left')
    to_next = np.where(k < len(ev), (ev[np.minimum(k, len(ev) - 1)] - tv) / hour_ns, 999)
    since = np.where(k > 0, (tv - ev[np.maximum(k - 1, 0)]) / hour_ns, 999)
    f['hrs_to_event'] = np.minimum(to_next, 168)
    f['hrs_since_event'] = np.minimum(since, 168)
    f['event_next_3h'] = (to_next < HORIZON).astype(int)
    f['event_next_24h'] = (to_next < 24).astype(int)
    f['event_last_3h'] = (since <= HORIZON).astype(int)
    for name, times in events.items():
        e = times.asi8
        j = np.searchsorted(e, tv, side='left')
        dd = np.where(j < len(e), (e[np.minimum(j, len(e) - 1)] - tv) / hour_ns, 999)
        f[f'{name}_next_3h'] = (dd < HORIZON).astype(int)

    fwd = c.shift(-HORIZON) / c - 1
    y_vol = (fwd.abs() > THRESH).astype(float).where(fwd.notna())
    y_dir = pd.Series(np.select([fwd > THRESH, fwd < -THRESH], [2, 0], default=1),
                      index=df.index).astype(float).where(fwd.notna())
    y_updown = (fwd > 0).astype(float).where(fwd.notna())
    return (f.assign(y_vol=y_vol, y_dir=y_dir, y_updown=y_updown, move=fwd.abs(), nb=c.pct_change().shift(-1))
            .replace([np.inf, -np.inf], np.nan).dropna())


def split(data):
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    return data.iloc[:i1 - HORIZON], data.iloc[i1:i2 - HORIZON], data.iloc[i2:]


# ================================================================ models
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
    per_hour = (pos * df['nb'] - COST * turnover).values
    blocks = [float(b.sum()) for b in np.array_split(per_hour, N_BLOCKS)]
    return {'pnl': float(per_hour.sum()), 'steady': min(blocks), 'blocks': blocks}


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


# ================================================================ memory of the best models between runs
# The best models are remembered by their SELECTION score only, never by the final test score.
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
    with open(MEMORY_FILE, 'w', encoding='utf-8') as fh:
        json.dump(mem, fh, indent=2)


def find_original_in_results(target):
    """For memory made before 'original' was recorded: the best model of the last run that started from scratch."""
    for path in sorted(glob.glob(os.path.join(RESULTS_DIR, f'*_{target}.json')), reverse=True):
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
    """Moves the memory file aside as a backup, so every run starts from scratch again."""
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
    """Turns remembered models back into genomes. Inputs that are not ticked now are dropped."""
    genomes = []
    for s in saved_models:
        mask = [f in s.get('inputs', []) for f in feats]
        if any(mask):
            g = {k: v for k, v in s.items() if k not in ('inputs', 'selection_score', 'saved')}
            g['mask'] = mask
            genomes.append(g)
    return genomes


# ================================================================ the search (runs in a background thread)
def run_search(data, target, feats, n_gens, n_per_gen, send, stop, seeds=(), goal='score'):
    from joblib import Parallel, delayed
    mk, key = metric_of(goal), mem_key(target, goal)
    rng = np.random.default_rng(int(time.time()) % 100000)
    d = data.assign(y=data[f'y_{target}'])
    train, val, test = split(d)
    send(('info', f'Training hours: {len(train)}  |  selection hours: {len(val)}  |  '
                  f'final test hours: {len(test)} ({test.index[0].date()} to {test.index[-1].date()})'))
    seeds = list(seeds)[:n_per_gen]
    elites, history, t0, done_total = [], [], time.time(), 0
    total = n_gens * n_per_gen
    with Parallel(n_jobs=N_JOBS, return_as='generator') as par:
        for gen in range(1, n_gens + 1):
            if gen == 1:
                # Remembered models from earlier runs (if any), then random new ones.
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

    send(('info', 'Testing the champion once on the final test hours...'))
    champ_b, champ_g, champ_r = elites[0]
    fit_all = pd.concat([train, val])
    test_res = evaluate(champ_g, feats, target, fit_all, test)
    no_news_mask = [m and f not in NEWS_FEATS for f, m in zip(feats, champ_g['mask'])]
    test_no_news = None
    if any(no_news_mask) and no_news_mask != champ_g['mask']:
        test_no_news = evaluate(dict(champ_g, mask=no_news_mask), feats, target, fit_all, test)
    result = {
        'target': target, 'goal': goal, 'memory_key': key,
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


# ================================================================ compare original vs latest
def saved_to_full_genome(s):
    feats = list(s['inputs'])
    g = {k: v for k, v in s.items() if k not in ('inputs', 'selection_score', 'saved')}
    g['mask'] = [True] * len(feats)
    return g, feats


def compare_models(data, target, mem_entry, goal='score'):
    mk = metric_of(goal)
    d = data.assign(y=data[f'y_{target}'])
    train, val, test = split(d)
    fit_all = pd.concat([train, val])
    out = {'target': target, 'goal': goal, 'test_period': f'{test.index[0].date()} to {test.index[-1].date()}',
           'runs': mem_entry.get('runs'), 'generations': mem_entry.get('generations'), 'models': {}}
    for name, s in [('Original', mem_entry['original']), ('Latest', mem_entry['models'][0])]:
        g, feats = saved_to_full_genome(s)
        out['models'][name] = {'kind': g['kind'], 'inputs': feats, 'saved': s.get('saved', mem_entry.get('updated')),
                               'val': evaluate(g, feats, target, train, val),
                               'test': evaluate(g, feats, target, fit_all, test)}
    bv, bt = baselines(train, val, target), baselines(fit_all, test, target)
    best = max(bv, key=lambda k: bv[k][mk])   # the rule is chosen on selection data, not on the test
    out['models'][f'Best simple rule'] = {'kind': best, 'inputs': [], 'saved': '', 'val': bv[best], 'test': bt[best]}
    return out


# ================================================================ the window
class GoldLab(tk.Tk):
    def __init__(self, selftest=None):
        super().__init__()
        self.title('Gold Lab - evolution of trading models')
        self.geometry('1280x960')
        self.minsize(1100, 900)
        self.q = queue.Queue()
        self.stop = threading.Event()
        self.data = None
        self.worker = None
        self.selftest = selftest
        self.history = []
        self.seed_note = ''
        self.last_result = None
        self.error_text = ''
        self.compare_win = None
        self.last_compare = None
        self._build()
        self.after(100, self._poll)
        if selftest:
            self.after(500, self._start_selftest)

    # ------------------------------------------------------------ number formatting
    def p(self, v, sign=False):
        """A fraction shown as a percentage with the chosen number of decimals."""
        if v is None or v != v:
            return '-'
        d = self._decimals()
        return f'{v:+.{d}%}' if sign else f'{v:.{d}%}'

    def _decimals(self):
        try:
            return min(5, max(1, int(self.decimals.get())))
        except (tk.TclError, ValueError):
            return 1

    # ------------------------------------------------------------ layout
    def _build(self):
        style = ttk.Style(self)
        try:
            style.theme_use('vista')
        except tk.TclError:
            pass
        style.configure('Head.TLabel', font=('Segoe UI', 11, 'bold'))
        style.configure('Big.TButton', font=('Segoe UI', 11, 'bold'), padding=6)

        left = ttk.Frame(self, padding=10)
        left.pack(side='left', fill='y')
        right = ttk.Frame(self, padding=10)
        right.pack(side='left', fill='both', expand=True)

        # What to predict
        ttk.Label(left, text='1. What to predict', style='Head.TLabel').pack(anchor='w')
        self.target = tk.StringVar(value='vol')
        for key, label in TARGETS.items():
            ttk.Radiobutton(left, text=label, value=key, variable=self.target,
                            command=self._on_target_change).pack(anchor='w', padx=8)

        # Goal of the evolution
        gl = ttk.Frame(left)
        gl.pack(anchor='w', padx=8, pady=(4, 0))
        ttk.Label(gl, text='Goal:', font=('Segoe UI', 9, 'bold')).grid(row=0, column=0, sticky='w')
        self.goal = tk.StringVar(value='steady')
        self.goal_btns = {}
        for i, (key, label) in enumerate(GOALS.items()):
            b = ttk.Radiobutton(gl, text=label, value=key, variable=self.goal, command=self._on_goal_change)
            b.grid(row=i // 2, column=1 + i % 2, sticky='w', padx=(6, 0))
            self.goal_btns[key] = b
        self.goal_note = ttk.Label(left, text='', foreground='#555')

        # Size of the run and display precision
        ttk.Label(left, text='2. Size of the run', style='Head.TLabel').pack(anchor='w', pady=(10, 0))
        row = ttk.Frame(left)
        row.pack(anchor='w', padx=8, pady=2)
        ttk.Label(row, text='Generations:').grid(row=0, column=0, sticky='w')
        self.n_gens = tk.IntVar(value=15)
        ttk.Spinbox(row, from_=1, to=100, textvariable=self.n_gens, width=7).grid(row=0, column=1, padx=6)
        ttk.Label(row, text='Models per generation:').grid(row=1, column=0, sticky='w', pady=2)
        self.n_models = tk.IntVar(value=1000)
        ttk.Spinbox(row, from_=10, to=5000, increment=100, textvariable=self.n_models, width=7).grid(row=1, column=1, padx=6)
        ttk.Label(row, text='Decimals shown in %:').grid(row=2, column=0, sticky='w')
        self.decimals = tk.IntVar(value=1)
        ttk.Spinbox(row, from_=1, to=5, textvariable=self.decimals, width=7,
                    command=self._on_decimals_change).grid(row=2, column=1, padx=6)
        self.decimals.trace_add('write', lambda *_: self._on_decimals_change())
        self.size_note = ttk.Label(left, text='', foreground='#555')
        self.size_note.pack(anchor='w', padx=8)
        self.n_gens.trace_add('write', lambda *_: self._update_note())
        self.n_models.trace_add('write', lambda *_: self._update_note())

        # Inputs
        head = ttk.Frame(left)
        head.pack(anchor='w', fill='x', pady=(10, 0))
        ttk.Label(head, text='3. Inputs the models may use', style='Head.TLabel').pack(side='left')
        ttk.Button(head, text='None', width=6, command=lambda: self._set_all(False)).pack(side='right')
        ttk.Button(head, text='All', width=5, command=lambda: self._set_all(True)).pack(side='right', padx=4)

        self.checks = {}
        box = ttk.Frame(left)
        box.pack(anchor='w', fill='x')
        frames = [ttk.Frame(box), ttk.Frame(box)]
        frames[0].grid(row=0, column=0, sticky='n')
        frames[1].grid(row=0, column=1, sticky='n', padx=(10, 0))
        for gi, (group, items) in enumerate(INPUT_GROUPS.items()):
            parent = frames[0] if gi in (0, 2) else frames[1]
            lf = ttk.LabelFrame(parent, text=group, padding=(6, 2))
            lf.pack(anchor='w', fill='x', pady=3)
            for key, label in items:
                var = tk.BooleanVar(value=True)
                ttk.Checkbutton(lf, text=label, variable=var, command=self._update_note).pack(anchor='w')
                self.checks[key] = var

        # Buttons
        btns = ttk.Frame(left)
        btns.pack(anchor='w', fill='x', pady=(12, 0))
        self.start_btn = ttk.Button(btns, text='Start', style='Big.TButton', command=self._start)
        self.start_btn.pack(side='left')
        self.stop_btn = ttk.Button(btns, text='Stop', command=self._stop, state='disabled')
        self.stop_btn.pack(side='left', padx=8)

        # Memory of the best models between runs
        mem = ttk.LabelFrame(left, text='Memory (best models are saved automatically after each run)', padding=6)
        mem.pack(anchor='w', fill='x', pady=(12, 0))
        self.mem_label = ttk.Label(mem, text='', wraplength=430, justify='left')
        self.mem_label.pack(anchor='w')
        mb = ttk.Frame(mem)
        mb.pack(anchor='w', pady=(6, 0))
        self.compare_btn = ttk.Button(mb, text='Compare original vs latest', command=self._compare)
        self.compare_btn.pack(side='left')
        self.reset_btn = ttk.Button(mb, text='Reset to original', command=self._reset_memory)
        self.reset_btn.pack(side='left', padx=8)

        # Right side: progress
        ttk.Label(right, text='Progress', style='Head.TLabel').pack(anchor='w')
        self.gen_label = ttk.Label(right, text='Generations: 0 of 0')
        self.gen_label.pack(anchor='w')
        self.gen_bar = ttk.Progressbar(right, maximum=1, length=600)
        self.gen_bar.pack(fill='x', pady=(0, 6))
        self.model_label = ttk.Label(right, text='Models in this generation: 0 of 0')
        self.model_label.pack(anchor='w')
        self.model_bar = ttk.Progressbar(right, maximum=1, length=600)
        self.model_bar.pack(fill='x')
        self.status = ttk.Label(right, text='Ready. Choose your settings and press Start.', foreground='#1a5fb4')
        self.status.pack(anchor='w', pady=(6, 4))

        # Chart
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.fig = Figure(figsize=(7, 2.8), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill='x')
        self._draw_chart()

        # Results
        ttk.Label(right, text='Results', style='Head.TLabel').pack(anchor='w', pady=(8, 0))
        tf = ttk.Frame(right)
        tf.pack(fill='both', expand=True)
        self.out = tk.Text(tf, wrap='word', font=('Consolas', 10), height=14, relief='solid', borderwidth=1)
        sb = ttk.Scrollbar(tf, command=self.out.yview)
        self.out.configure(yscrollcommand=sb.set)
        self.out.pack(side='left', fill='both', expand=True)
        sb.pack(side='right', fill='y')
        for widget in (self.out,):
            widget.tag_configure('h', font=('Consolas', 10, 'bold'))
            widget.tag_configure('good', foreground='#1e7b34')
            widget.tag_configure('bad', foreground='#b3261e')
            widget.tag_configure('warn', foreground='#9a6700')
        self._update_note()
        self._sync_goal()
        self._refresh_memory_label()

    def _sync_goal(self):
        """'Big move or quiet' does not pick a direction, so it cannot be traded: its goal is the score."""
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
        return mem_key(self.target.get(), self._goal())

    def _on_goal_change(self):
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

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
        self.size_note.configure(text=f'{total:,} models in total  |  {n_in} inputs ticked  |  '
                                      f'about {max(1, round(total / 1000 * 0.4))} min')

    def _on_decimals_change(self):
        if not hasattr(self, 'out'):
            return
        self._render_results()
        self._draw_chart()
        self._refresh_memory_label()
        if self.compare_win is not None and self.last_compare is not None:
            self._fill_compare(self.last_compare)

    # ------------------------------------------------------------ memory
    def _refresh_memory_label(self):
        if not hasattr(self, 'mem_label'):
            return
        t, goal = self.target.get(), self._goal()
        m = load_memory().get(self._key())
        name = f'{SHORT_NAME[t]}, goal {GOAL_NAME[goal]}'
        if m and m.get('models'):
            best = max(s['selection_score'] for s in m['models'])
            what = {'profit': f'best selection profit {self.p(best, sign=True)}',
                    'steady': f'best worst-third profit {self.p(best, sign=True)}'}.get(
                goal, f'best selection score {self.p(best)}')
            self.mem_label.configure(
                text=f'{name}: {len(m["models"])} best models saved from {m["runs"]} run(s), '
                     f'{m["generations"]} generations in total ({what}, '
                     f'saved {m["updated"]}). The next run starts from them.', foreground='#1e7b34')
            self.compare_btn.configure(state='normal' if self.worker is None or not self.worker.is_alive() else 'disabled')
        else:
            self.mem_label.configure(text=f'{name}: nothing saved yet. The next run starts from scratch.',
                                     foreground='#555')
            self.compare_btn.configure(state='disabled')

    def _on_target_change(self):
        self._sync_goal()
        self._refresh_memory_label()
        if not self.history:
            self._draw_chart()

    def _reset_memory(self):
        from tkinter import messagebox
        if not messagebox.askyesno('Reset to original',
                                   'Forget all saved models (for every prediction type)?\n\n'
                                   'The next run will start from scratch. '
                                   'The old memory is kept as a backup file in the trading folder.'):
            return
        backup = reset_memory()
        self._refresh_memory_label()
        self.status.configure(text='Memory reset. Runs now start from scratch.'
                                   + (f' Backup: {os.path.basename(backup)}' if backup else ''),
                              foreground='#1e7b34')

    # ------------------------------------------------------------ chart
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
            if goal == 'steady' and all('best_pnl' in h for h in self.history):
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
            ax.set_ylabel('Profit on selection hours\n(after costs)')
            ax.set_title('Goal: most profit. Above the dashed line = making money', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        elif goal == 'steady':
            ax.set_ylabel('Profit in the worst third\nof selection hours')
            ax.set_title('Goal: steady profit. Above the dashed line = made money in every third', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v, sign=True))
        else:
            ax.set_ylabel('Score on selection data')
            ax.set_title('Goal: most correct guesses. Above the dashed line = better than chance', fontsize=9)
            ax.yaxis.set_major_formatter(lambda v, _: self.p(v))
        ax.grid(alpha=0.3)
        ax.legend(loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=8, borderaxespad=0)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ------------------------------------------------------------ run control
    def _get_data(self):
        if self.data is None:
            self.q.put(('info', 'Downloading hourly gold prices (GC=F)...'))
            self.data = build_data(load_hourly())
        return self.data

    def _busy(self, busy):
        self.start_btn.configure(state='disabled' if busy else 'normal')
        self.stop_btn.configure(state='disabled')
        self.reset_btn.configure(state='disabled' if busy else 'normal')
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
        target, goal = self.target.get(), self._goal()
        seeds = unpack_saved(load_memory().get(mem_key(target, goal), {}).get('models', []), feats)
        self.run_info = (target, feats, n_gens, n_models, goal)
        self.history, self.last_result, self.error_text = [], None, ''
        self.seed_note = (f'Starting from {len(seeds)} remembered models from earlier runs '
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
        self.worker = threading.Thread(target=self._work, args=(target, feats, n_gens, n_models, seeds, goal),
                                       daemon=True)
        self.worker.start()

    def _work(self, target, feats, n_gens, n_models, seeds, goal):
        try:
            run_search(self._get_data(), target, feats, n_gens, n_models, self.q.put, self.stop, seeds, goal)
        except Exception as e:
            self.q.put(('error', f'{type(e).__name__}: {e}'))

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
            _, gens_done, target, elites, fresh = msg
            if elites:
                save_memory(target, elites, gens_done, started_fresh=fresh)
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

    # ------------------------------------------------------------ results text (redrawn when decimals change)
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
                            f'| best kind {h["best_kind"]} with {h["best_inputs"]} inputs\n')
        if self.last_result:
            self._write_result(self.last_result)
        if self.error_text:
            o.insert('end', f'\nERROR: {self.error_text}\n', 'bad')
        o.see('end')

    def _table(self, o, t, rows):
        w = 8 + self._decimals()
        if t == 'vol':
            o.insert('end', f'{"Strategy":<34}{"Score":>{w}}{"Says BIG":>{w + 2}}{"Move if BIG":>{w + 5}}'
                            f'{"Move if QUIET":>{w + 7}}\n', 'h')
            for name, s in rows:
                o.insert('end', f'{name:<34}{self.p(s["bacc"]):>{w}}{self.p(s["said_big"]):>{w + 2}}'
                                f'{self.p(s["move_big"]):>{w + 5}}{self.p(s["move_quiet"]):>{w + 7}}\n')
        else:
            third = 'Says SIDEWAYS' if t == 'dir' else 'Says UP'
            key = 'said_sideways' if t == 'dir' else 'said_up'
            o.insert('end', f'{"Strategy":<34}{"Score":>{w}}{"Accuracy":>{w + 2}}{third:>{w + 5}}'
                            f'{"Profit/loss":>{w + 5}}{"Worst third":>{w + 5}}\n', 'h')
            for name, s in rows:
                o.insert('end', f'{name:<34}{self.p(s["bacc"]):>{w}}{self.p(s["acc"]):>{w + 2}}{self.p(s[key]):>{w + 5}}')
                for k in ('pnl', 'steady'):
                    v = s.get(k, float('nan'))
                    tag = 'good' if v > 0.00005 else ('bad' if v < -0.00005 else ())
                    o.insert('end', f'{self.p(v, sign=True):>{w + 5}}', tag)
                o.insert('end', '\n')

    def _write_result(self, r):
        t, o = r['target'], self.out
        o.insert('end', f'\nFINAL TEST on hours never used for training or choosing ({r["test_period"]})\n', 'h')
        o.insert('end', f'Prediction: {SHORT_NAME[t]}   |   chance level: {self.p(CHANCE[t])}   |   '
                        f'run time: {r["minutes"]} min\n\n')
        rows = [('Evolved champion', r['test'])]
        if r['test_without_news']:
            rows.append(('Champion, news inputs removed', r['test_without_news']))
        rows += list(r['baselines_test'].items())
        self._table(o, t, rows)

        goal = r.get('goal', 'score')
        mk, prof = metric_of(goal), goal in MONEY_GOALS
        best_rule = max(r['baselines_test'].values(), key=lambda s: s[mk])[mk]
        champ, val = r['test'][mk], r['validation'][mk]
        word = {'profit': 'Profit', 'steady': 'Worst-third profit'}.get(goal, 'Score')
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', f'- Goal of this run: most {GOAL_NAME[goal]}.\n')
        if goal == 'steady':
            o.insert('end', '- "Worst third" = the hours are cut into 3 equal time blocks; it is the profit of the '
                            'worst block. Above 0% means it made money in every block.\n')
        if 'blocks' in r['test']:
            b = '  |  '.join(self.p(x, sign=True) for x in r['test']['blocks'])
            o.insert('end', f'- Champion\'s profit in each third of the test hours: {b}\n')
        o.insert('end', f'- {word} on selection data {self.p(val, sign=prof)}, on the final test '
                        f'{self.p(champ, sign=prof)}. A big drop means the generations mostly memorised '
                        f'the selection data.\n')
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
                            f'on the test hours (after costs).\n', 'good' if pnl > 0 else 'bad')
        if r['test_without_news']:
            diff = champ - r['test_without_news'][mk]
            o.insert('end', f'- News inputs changed the test {word.lower()} by {self.p(diff, sign=True)}.\n')
        o.insert('end', f'- Champion: {r["champion"]["kind"]} using {", ".join(r["champion"]["inputs"])}\n')
        if r.get('started_from_memory'):
            o.insert('end', f'- Careful: this run started from {r["started_from_memory"]} remembered models. '
                            'The final test hours have been looked at in earlier runs too, so the more runs '
                            'you chain, the less this test score can be trusted. Press "Reset to original" '
                            'for a fully fresh check.\n', 'warn')
        o.insert('end', f'- Saved to: {r["saved_to"]}\n')
        o.insert('end', 'Research only. Not financial advice.\n')

    # ------------------------------------------------------------ compare original vs latest
    def _compare(self):
        target, goal, key = self.target.get(), self._goal(), self._key()
        entry = load_memory().get(key)
        if not entry or not entry.get('models'):
            self.status.configure(text='Nothing saved yet for this prediction type and goal. Run it first.',
                                  foreground='#b3261e')
            return
        entry = dict(entry)
        if not entry.get('original'):
            entry['original'] = find_original_in_results(key) or entry['models'][0]
        self._busy(True)
        self.status.configure(text='Re-testing the original and the latest model on the same hours...',
                              foreground='#1a5fb4')

        def work():
            try:
                self.q.put(('compare', compare_models(self._get_data(), target, entry, goal)))
            except Exception as e:
                self.q.put(('error', f'{type(e).__name__}: {e}'))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def _show_compare(self, c):
        if self.compare_win is None or not self.compare_win.winfo_exists():
            win = tk.Toplevel(self)
            win.geometry('980x720')
            win.protocol('WM_DELETE_WINDOW', self._close_compare)
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            win.fig = Figure(figsize=(9, 3.2), dpi=100)
            win.ax = win.fig.add_subplot(111)
            win.canvas = FigureCanvasTkAgg(win.fig, master=win)
            win.canvas.get_tk_widget().pack(fill='x', padx=10, pady=(10, 0))
            win.text = tk.Text(win, wrap='word', font=('Consolas', 10), relief='solid', borderwidth=1)
            win.text.pack(fill='both', expand=True, padx=10, pady=10)
            win.text.tag_configure('h', font=('Consolas', 10, 'bold'))
            win.text.tag_configure('good', foreground='#1e7b34')
            win.text.tag_configure('bad', foreground='#b3261e')
            win.text.tag_configure('warn', foreground='#9a6700')
            self.compare_win = win
        self.compare_win.title(f'Compare original vs latest - {SHORT_NAME[c["target"]]}')
        self._fill_compare(c)
        self.compare_win.lift()

    def _close_compare(self):
        self.compare_win.destroy()
        self.compare_win = None

    def _fill_compare(self, c):
        win, t = self.compare_win, c['target']
        goal = c.get('goal', 'score')
        mk, prof = metric_of(goal), goal in MONEY_GOALS
        names = list(c['models'])
        colors = {'Original': '#9a9a9a', 'Latest': '#1a5fb4', 'Best simple rule': '#e66100'}

        ax = win.ax
        ax.clear()
        x = np.arange(2)
        width = 0.26
        allv = [c['models'][n][k][mk] for n in names for k in ('val', 'test')]
        span = (max(allv + [0]) - min(allv + [0])) or 0.01
        for i, name in enumerate(names):
            m = c['models'][name]
            vals = [m['val'][mk], m['test'][mk]]
            bars = ax.bar(x + (i - 1) * width, vals, width, label=name, color=colors.get(name, '#555'))
            for b, v in zip(bars, vals):
                below = prof and v < 0
                ax.text(b.get_x() + b.get_width() / 2, v - (0.02 * span if below else 0), self.p(v, sign=prof),
                        ha='center', va='top' if below else 'bottom', fontsize=8)
        ax.set_xticks(x, ['Selection data (used to pick models)', f'Final test ({c["test_period"]})'])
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
            ax.set_ylabel('Score')
            ax.set_title('Goal: most correct guesses. Above the dashed line = better than chance', fontsize=9)
        ax.legend(fontsize=8, loc='upper right')
        ax.grid(axis='y', alpha=0.3)
        win.fig.tight_layout()
        win.canvas.draw_idle()

        o = win.text
        o.delete('1.0', 'end')
        o.insert('end', f'{SHORT_NAME[t]}, goal {GOAL_NAME[goal]}: original model vs latest model, '
                        f're-tested on the same hours\n', 'h')
        o.insert('end', f'Between them: {c["runs"]} run(s), {c["generations"]} generations in total. '
                        f'Chance level: {self.p(CHANCE[t])}.\n\n')
        rows_val = [(f'{n}', c['models'][n]['val']) for n in names]
        rows_test = [(f'{n}', c['models'][n]['test']) for n in names]
        o.insert('end', 'Selection data (the data used to choose the models)\n', 'h')
        self._table(o, t, rows_val)
        o.insert('end', f'\nFinal test ({c["test_period"]})\n', 'h')
        self._table(o, t, rows_test)

        orig, last = c['models']['Original'], c['models']['Latest']
        dv = last['val'][mk] - orig['val'][mk]
        dt = last['test'][mk] - orig['test'][mk]
        o.insert('end', '\nWhat it means\n', 'h')
        o.insert('end', f'- On the selection data the latest model\'s {GOAL_NAME[goal]} is {self.p(dv, sign=True)} '
                        f'vs the original.\n')
        o.insert('end', f'- On the final test the latest model\'s {GOAL_NAME[goal]} is {self.p(dt, sign=True)} '
                        f'vs the original.\n',
                 'good' if dt > 0.002 else ('bad' if dt < -0.002 else ()))
        if dv > 0.005 and dt <= 0.002:
            o.insert('end', '- The extra runs improved the selection score but not the test score: '
                            'the later generations mostly memorised the selection data.\n', 'warn')
        elif dt > 0.002:
            o.insert('end', '- The latest model also did better on the test. Because the test hours were seen '
                            'in every run, confirm it with "Reset to original" and a fresh run.\n', 'warn')
        o.insert('end', f'\nOriginal ({orig["saved"]}): {orig["kind"]} using {", ".join(orig["inputs"])}\n')
        o.insert('end', f'Latest: {last["kind"]} using {", ".join(last["inputs"])}\n')
        o.insert('end', f'Best simple rule (chosen on selection data): {c["models"]["Best simple rule"]["kind"]}\n')

    # ------------------------------------------------------------ self test (for checking the app)
    def _start_selftest(self):
        self.n_gens.set(3)
        self.n_models.set(40)
        for flag, t in (('--dir', 'dir'), ('--updown', 'updown')):
            if flag in sys.argv:
                self.target.set(t)
        self._sync_goal()
        if '--score' in sys.argv:
            self.goal.set('score')
        if '--decimals' in sys.argv:
            self.decimals.set(int(sys.argv[sys.argv.index('--decimals') + 1]))
        self._refresh_memory_label()
        if '--compare-only' in sys.argv:
            self._compare()
        else:
            self._start()

    def _selftest_shot(self):
        """Saves the window's charts and texts to files (no screen capture), then closes."""
        self.update()
        base = self.selftest.replace('.png', '')
        self.fig.savefig(base + '_chart.png')
        with open(base + '_results.txt', 'w', encoding='utf-8') as fh:
            fh.write(f'STATUS: {self.status.cget("text")}\nMEMORY: {self.mem_label.cget("text")}\n')
            fh.write(f'LAYOUT: window needs {self.winfo_reqheight()} px high, has {self.winfo_height()} px\n\n')
            fh.write(self.out.get('1.0', 'end'))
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
    GoldLab(selftest=shot).mainloop()
