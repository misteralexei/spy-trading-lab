"""
Evolutionary search for gold, with a NEWS factor: the official US release calendar.

News events used (dates read from federalreserve.gov and bls.gov on 2026-11-29):
  FOMC  Federal Reserve rate decision, 14:00 New York time
  CPI   inflation report, 08:30 New York time
  NFP   jobs report, 08:30 New York time
These are the scheduled news releases that move gold the most. Their times are known in advance,
so the model may use "a release is coming in the next 3 hours" without seeing the future.

Targets (choose with --target):
  vol  BIG move (more than 0.2% either way in the next 3 hours) or QUIET
  dir  UP (> +0.2%), DOWN (< -0.2%) or SIDEWAYS over the next 3 hours

Method:
  15 generations of 1000 models each (15,000 models).
  Generation 1: 1000 random models (logistic regression, LightGBM or a small neural network,
                each with a random set of inputs and random settings).
  Generations 2-15: keep the 20 best so far, make 1000 slightly changed copies of them.
  Selection uses VALIDATION data only. The champion is tested once on the last block of time.

Run:  python gold_news_evolution.py --target vol
      python gold_news_evolution.py --target dir
      add --smoke for a tiny quick check
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SMOKE = '--smoke' in sys.argv
TARGET = sys.argv[sys.argv.index('--target') + 1] if '--target' in sys.argv else 'vol'
assert TARGET in ('vol', 'dir')
N_PER_GEN = 30 if SMOKE else 1000
N_GENS = 3 if SMOKE else 15
N_ELITE = 20
N_JOBS = 10
THRESH = 0.002
HORIZON = 3
COST = 0.0003
RNG = np.random.default_rng(23 if TARGET == 'vol' else 29)
PREFIX = f'gold_news_{TARGET}' + ('_smoke' if SMOKE else '')
NY = 'America/New_York'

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

PRICE_FEATS = ['ret_1', 'ret_3', 'ret_6', 'ret_12', 'ret_24', 'abs_ret_1', 'abs_ret_3',
               'vol_6', 'vol_24', 'vol_72', 'vol_ratio', 'range_1', 'range_avg_12',
               'ma_ratio_12', 'ma_ratio_48', 'rsi_14', 'vol_chg_12', 'volume_rel_24', 'hour', 'weekday']
NEWS_FEATS = ['hrs_to_event', 'hrs_since_event', 'event_next_3h',
              'fomc_next_3h', 'cpi_next_3h', 'nfp_next_3h', 'event_next_24h', 'event_last_3h']
FEATS = PRICE_FEATS + NEWS_FEATS

RANGES = {'C': (1e-3, 10), 'lr': (0.01, 0.1), 'lr_init': (1e-4, 1e-2), 'alpha': (1e-5, 1e-1),
          'n': (50, 300), 'leaves': (4, 32), 'mcs': (20, 200), 'h': (4, 64)}
LOG_SCALE = {'C', 'alpha', 'lr_init'}
INTS = {'n', 'leaves', 'mcs', 'h'}


def event_times(dates, hhmm):
    return pd.DatetimeIndex(pd.to_datetime([f'{d} {hhmm}' for d in dates])).tz_localize(NY)


EVENTS = {'fomc': event_times(FOMC, '14:00'), 'cpi': event_times(CPI, '08:30'),
          'nfp': event_times(NFP, '08:30')}
ALL_EVENTS = EVENTS['fomc'].append(EVENTS['cpi']).append(EVENTS['nfp']).sort_values()


def load_hourly():
    raw = yf.download('GC=F', period='730d', interval='1h', auto_adjust=True, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
    if len(raw) < 1000:
        raise SystemExit('Could not download enough hourly data.')
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize('UTC')
    raw.index = raw.index.tz_convert(NY)
    return raw


def news_features(index):
    """Each bar's close is the decision time (bar start + 1 hour)."""
    t = (index + pd.Timedelta(hours=1)).tz_convert(NY).as_unit('ns')
    ev = ALL_EVENTS.as_unit('ns').asi8
    tv = t.asi8
    hour_ns = 3_600_000_000_000
    nxt = np.searchsorted(ev, tv, side='left')       # first release at or after the decision time
    to_next = np.where(nxt < len(ev), (ev[np.minimum(nxt, len(ev) - 1)] - tv) / hour_ns, 999)
    since = np.where(nxt > 0, (tv - ev[np.maximum(nxt - 1, 0)]) / hour_ns, 999)
    f = pd.DataFrame(index=index)
    f['hrs_to_event'] = np.minimum(to_next, 168)
    f['hrs_since_event'] = np.minimum(since, 168)
    f['event_next_3h'] = (to_next < HORIZON).astype(int)
    f['event_next_24h'] = (to_next < 24).astype(int)
    f['event_last_3h'] = (since <= HORIZON).astype(int)
    for name, times in EVENTS.items():
        e = times.as_unit('ns').asi8
        k = np.searchsorted(e, tv, side='left')
        d = np.where(k < len(e), (e[np.minimum(k, len(e) - 1)] - tv) / hour_ns, 999)
        f[f'{name}_next_3h'] = (d < HORIZON).astype(int)
    return f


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
    f = f.join(news_features(df.index))

    fwd = c.shift(-HORIZON) / c - 1
    if TARGET == 'vol':
        y = (fwd.abs() > THRESH).astype(float)
    else:
        y = pd.Series(np.select([fwd > THRESH, fwd < -THRESH], [2, 0], default=1), index=df.index).astype(float)
    y[fwd.isna()] = np.nan
    nb = c.pct_change().shift(-1)
    return f.assign(y=y, move=fwd.abs(), nb=nb).replace([np.inf, -np.inf], np.nan).dropna()


def random_value(k):
    lo, hi = RANGES[k]
    if k in INTS:
        return int(RNG.integers(lo, hi + 1))
    if k in LOG_SCALE:
        return float(math.exp(RNG.uniform(math.log(lo), math.log(hi))))
    return float(RNG.uniform(lo, hi))


def random_genome():
    mask = [bool(x) for x in (RNG.random(len(FEATS)) < 0.5)]
    if not any(mask):
        mask[int(RNG.integers(len(FEATS)))] = True
    g = {'kind': str(RNG.choice(['logit', 'lgbm', 'mlp'])), 'mask': mask}
    for k in RANGES:
        g[k] = random_value(k)
    return g


def perturb(v, k):
    lo, hi = RANGES[k]
    nv = min(max(v * math.exp(RNG.normal(0, 0.2)), lo), hi)
    return int(round(nv)) if k in INTS else float(nv)


def mutate(parent):
    g = {'kind': parent['kind'], 'mask': list(parent['mask'])}
    for k in RANGES:
        g[k] = perturb(parent[k], k) if RNG.random() < 0.5 else parent[k]
    for i in range(len(FEATS)):
        if RNG.random() < 0.06:
            g['mask'][i] = not g['mask'][i]
    if not any(g['mask']):
        g['mask'][int(RNG.integers(len(FEATS)))] = True
    if RNG.random() < 0.05:
        g['kind'] = str(RNG.choice(['logit', 'lgbm', 'mlp']))
    return g


def make_model(g):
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


def score(pred, df):
    pred = np.asarray(pred).astype(int)
    y = df['y'].astype(int).values
    out = {'bacc': float(balanced_accuracy_score(y, pred)), 'acc': float((pred == y).mean())}
    if TARGET == 'vol':
        move = df['move'].values
        out['said_big_share'] = float(pred.mean())
        out['avg_move_said_big'] = float(move[pred == 1].mean()) if (pred == 1).any() else float('nan')
        out['avg_move_said_quiet'] = float(move[pred == 0].mean()) if (pred == 0).any() else float('nan')
    else:
        pos = pd.Series(np.select([pred == 2, pred == 0], [1, -1], default=0), index=df.index)
        turnover = pos.diff().abs().fillna(pos.abs())
        out['pnl_sum'] = float((pos * df['nb'] - COST * turnover).sum())
        out['sideways_share'] = float((pred == 1).mean())
    return out


def cols_of(g):
    return [f for f, m in zip(FEATS, g['mask']) if m]


def evaluate(g, fit_df, eval_df):
    try:
        cols = cols_of(g)
        m = make_model(g).fit(fit_df[cols], fit_df['y'].astype(int))
        res = score(m.predict(eval_df[cols]), eval_df)
        res['n_features'] = len(cols)
        res['n_news'] = sum(c in NEWS_FEATS for c in cols)
        return res
    except Exception:
        return None


def baselines(fit_df, df):
    out = {}
    if TARGET == 'vol':
        out['Always BIG'] = score(np.ones(len(df)), df)
        out['Last 3 hours moved > 0.2%'] = score((df['abs_ret_3'] > THRESH).values, df)
        hour_big = fit_df.groupby('hour')['y'].mean()
        hour_rule = (df['hour'].map(hour_big).fillna(0) > 0.5).values
        out['Usually-big hour of day'] = score(hour_rule, df)
        out['News release in next 3 hours'] = score(df['event_next_3h'].values == 1, df)
        out['Usually-big hour OR news coming'] = score(hour_rule | (df['event_next_3h'].values == 1), df)
    else:
        out['Always SIDEWAYS'] = score(np.ones(len(df)), df)
        out['Always UP'] = score(np.full(len(df), 2), df)
        out['Repeat last 3 hours direction'] = score(
            np.select([df['ret_3'] > THRESH, df['ret_3'] < -THRESH], [2, 0], default=1), df)
        hour_mode = fit_df.groupby('hour')['y'].agg(lambda s: s.value_counts().idxmax())
        out['Most common outcome for this hour'] = score(df['hour'].map(hour_mode).fillna(1).values, df)
    return out


def describe(g):
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items() if k != 'mask'} | {'features': cols_of(g)}


def fmt(name, r):
    if TARGET == 'vol':
        return (f'  {name:<36} balanced acc {r["bacc"]:.3f} | says BIG {r["said_big_share"]:5.1%} '
                f'| avg move when BIG {r["avg_move_said_big"]:.3%} vs QUIET {r["avg_move_said_quiet"]:.3%}')
    return (f'  {name:<36} balanced acc {r["bacc"]:.3f} | accuracy {r["acc"]:.3f} '
            f'| PnL sum {r["pnl_sum"]:+.2%} | says SIDEWAYS {r["sideways_share"]:5.1%}')


def main():
    raw = load_hourly()
    data = build_data(raw)
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    train = data.iloc[:i1 - HORIZON]
    val = data.iloc[i1:i2 - HORIZON]
    test = data.iloc[i2:]
    chance = 0.5 if TARGET == 'vol' else 1 / 3
    print(f'Target: {TARGET} | GC=F hourly rows: {n} | {data.index[0]} to {data.index[-1]}')
    print(f'Train {len(train)} ({train.index[0].date()} to {train.index[-1].date()}) | '
          f'Validation {len(val)} ({val.index[0].date()} to {val.index[-1].date()}) | '
          f'Test {len(test)} ({test.index[0].date()} to {test.index[-1].date()})')
    print(f'Hours with a news release in the next 3 hours: {data["event_next_3h"].mean():.1%} '
          f'({int(data["event_next_3h"].sum())} hours)')
    if TARGET == 'vol':
        print(f'Share of BIG hours: all {data["y"].mean():.1%} | with news coming '
              f'{data.loc[data.event_next_3h == 1, "y"].mean():.1%} | without '
              f'{data.loc[data.event_next_3h == 0, "y"].mean():.1%}')
    else:
        dist = data['y'].value_counts(normalize=True).sort_index()
        print(f'Label shares: DOWN {dist.get(0, 0):.1%} | SIDEWAYS {dist.get(1, 0):.1%} | UP {dist.get(2, 0):.1%}')
    print(f'Chance level for balanced accuracy: {chance:.1%}\n', flush=True)

    all_rows, elites, history = [], [], []
    with Parallel(n_jobs=N_JOBS) as pool_exec:
        for gen in range(1, N_GENS + 1):
            if gen == 1:
                new = [random_genome() for _ in range(N_PER_GEN)]
            else:
                new = [mutate(elites[int(RNG.integers(len(elites)))][1]) for _ in range(N_PER_GEN)]
            results = pool_exec(delayed(evaluate)(g, train, val) for g in new)
            scored = []
            for i, (g, res) in enumerate(zip(new, results)):
                if res is None:
                    continue
                scored.append((res['bacc'], g, res))
                all_rows.append({'gen': gen, 'id': i, 'kind': g['kind'], **res, 'genome': json.dumps(describe(g))})
            pool = elites + scored
            pool.sort(key=lambda t: t[0], reverse=True)
            elites = pool[:N_ELITE]
            best_b, best_g, best_r = elites[0]
            new_b = [b for b, _, _ in scored]
            med = float(np.median(new_b)) if new_b else float('nan')
            history.append({'gen': gen, 'models': len(scored), 'best_val_bacc': best_b, 'median_new_val_bacc': med,
                            'best_kind': best_g['kind'], 'best_features': best_r['n_features'],
                            'best_news_features': best_r['n_news']})
            print(f'Gen {gen:2d} | {len(scored)} models | best validation balanced accuracy {best_b:.3f} '
                  f'| median of this generation {med:.3f} | best kind {best_g["kind"]} '
                  f'| inputs {best_r["n_features"]} (news {best_r["n_news"]})', flush=True)

    champ_b, champ_g, champ_r = elites[0]
    fit_all = pd.concat([train, val])
    test_res = evaluate(champ_g, fit_all, test)

    # Same champion with its news inputs removed, to measure what the news adds.
    no_news = dict(champ_g, mask=[m and f not in NEWS_FEATS for f, m in zip(FEATS, champ_g['mask'])])
    test_no_news = evaluate(no_news, fit_all, test) if any(no_news['mask']) else None

    base_val = baselines(train, val)
    base_test = baselines(fit_all, test)

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, f'{PREFIX}_all_runs.csv'), index=False)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, f'{PREFIX}_generations.csv'), index=False)
    with open(os.path.join(OUT_DIR, f'{PREFIX}_champion.json'), 'w', encoding='utf-8') as fh:
        json.dump({'champion': describe(champ_g), 'validation': champ_r, 'test': test_res,
                   'test_without_news_inputs': test_no_news,
                   'baselines_validation': base_val, 'baselines_test': base_test}, fh, indent=2)

    print('\nChampion (chosen on validation):')
    print(json.dumps(describe(champ_g), indent=2))
    print('\nVALIDATION:')
    print(fmt('Evolved champion', champ_r))
    for k, r in base_val.items():
        print(fmt(k, r))
    print(f'\nTEST (last 15% of hours, {test.index[0].date()} to {test.index[-1].date()}, used once):')
    print(fmt('Evolved champion', test_res))
    if test_no_news:
        print(fmt('Champion with news inputs removed', test_no_news))
    for k, r in base_test.items():
        print(fmt(k, r))
    print(f'\nResults saved in: {OUT_DIR}')


if __name__ == '__main__':
    main()
