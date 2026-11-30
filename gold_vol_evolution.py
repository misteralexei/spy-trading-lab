"""
Evolutionary search for a gold VOLATILITY model (hourly bars, price and date only).

Task: from features known at the close of hour t, predict whether the next 3 hours will be
  BIG    the price moves more than 0.2% in either direction
  QUIET  otherwise
This does not predict direction (up or down), only whether a large move is coming.

Method (same as gold_evolution.py):
  Generation 0: 1000 random strategies (logistic regression, LightGBM, or a small neural network,
                each with a random feature set and random settings).
  Generations 1-10: keep the 10 best, make 200 mutated copies of them, keep the best 10 again.
  Selection uses VALIDATION data only. The champion is tested once on the last block of time.

Simple rules are scored on the same test hours, so we can see whether evolution adds anything:
  - always BIG
  - "last 3 hours moved more than 0.2%"  (volatility tends to persist)
  - "this hour of the day is usually big" (learned from past data)
  - logistic regression on recent volatility only

Run:  python gold_vol_evolution.py            (full run)
      python gold_vol_evolution.py --smoke    (tiny quick check)
"""

import json
import math
import os
import sys

import numpy as np
import pandas as pd
import yfinance as yf
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
SMOKE = '--smoke' in sys.argv
N_GEN0 = 20 if SMOKE else 1000
N_CHILD = 5 if SMOKE else 200
N_ELITE = 10
N_GEN = 2 if SMOKE else 10
THRESH = 0.002     # a move larger than 0.2% in 3 hours counts as BIG
HORIZON = 3        # hours ahead
RNG = np.random.default_rng(11)
PREFIX = 'gold_vol_smoke' if SMOKE else 'gold_vol'

FEATS = ['ret_1', 'ret_3', 'ret_6', 'ret_24', 'abs_ret_1', 'abs_ret_3',
         'vol_6', 'vol_24', 'vol_72', 'vol_ratio', 'range_1', 'range_avg_12',
         'ma_ratio_48', 'rsi_14', 'vol_chg_12', 'volume_rel_24', 'hour', 'weekday']

RANGES = {'C': (1e-3, 10), 'lr': (0.01, 0.1), 'lr_init': (1e-4, 1e-2), 'alpha': (1e-5, 1e-1),
          'n': (50, 300), 'leaves': (4, 32), 'mcs': (20, 200), 'h': (4, 64)}
LOG_SCALE = {'C', 'alpha', 'lr_init'}
INTS = {'n', 'leaves', 'mcs', 'h'}


def load_hourly():
    for ticker in ['GC=F', 'GLD']:
        raw = yf.download(ticker, period='730d', interval='1h', auto_adjust=True, progress=False)
        if isinstance(raw.columns, pd.MultiIndex):
            raw.columns = raw.columns.get_level_values(0)
        raw = raw[['Open', 'High', 'Low', 'Close', 'Volume']].dropna()
        if len(raw) > 1000:
            return ticker, raw
    raise SystemExit('Could not download enough hourly data.')


def build_data(df):
    c, h, lo, v = df['Close'], df['High'], df['Low'], df['Volume']
    r = c.pct_change()
    f = pd.DataFrame(index=df.index)
    for n in [1, 3, 6, 24]:
        f[f'ret_{n}'] = c.pct_change(n)
    f['abs_ret_1'] = r.abs()
    f['abs_ret_3'] = c.pct_change(3).abs()
    for n in [6, 24, 72]:
        f[f'vol_{n}'] = r.rolling(n).std()
    f['vol_ratio'] = f['vol_6'] / f['vol_72']
    hl = (h - lo) / c
    f['range_1'] = hl
    f['range_avg_12'] = hl.rolling(12).mean()
    f['ma_ratio_48'] = c / c.rolling(48).mean() - 1
    d = c.diff()
    g = d.clip(lower=0).rolling(14).mean()
    l = (-d.clip(upper=0)).rolling(14).mean()
    f['rsi_14'] = 100 - 100 / (1 + g / l)
    f['vol_chg_12'] = v.pct_change(12)
    f['volume_rel_24'] = v / v.rolling(24).mean()
    f['hour'] = df.index.hour
    f['weekday'] = df.index.day_of_week

    fwd = c.shift(-HORIZON) / c - 1
    y = (fwd.abs() > THRESH).astype(float).where(fwd.notna())
    return f.assign(y=y, move=fwd.abs()).replace([np.inf, -np.inf], np.nan).dropna()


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
        if RNG.random() < 0.08:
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


def score(pred, eval_df):
    """pred: 1 = BIG, 0 = QUIET."""
    pred = np.asarray(pred).astype(int)
    y = eval_df['y'].astype(int).values
    move = eval_df['move'].values
    big, quiet = move[pred == 1], move[pred == 0]
    return {
        'bacc': float(balanced_accuracy_score(y, pred)),
        'acc': float((pred == y).mean()),
        'said_big_share': float(pred.mean()),
        'avg_move_said_big': float(big.mean()) if len(big) else float('nan'),
        'avg_move_said_quiet': float(quiet.mean()) if len(quiet) else float('nan'),
    }


def evaluate(g, fit_df, eval_df):
    cols = [f for f, m in zip(FEATS, g['mask']) if m]
    m = make_model(g).fit(fit_df[cols], fit_df['y'].astype(int))
    return score(m.predict(eval_df[cols]), eval_df) | {'n_features': len(cols)}


def baselines(fit_df, eval_df):
    out = {}
    out['Always BIG'] = score(np.ones(len(eval_df)), eval_df)
    out['Last 3 hours moved > 0.2%'] = score((eval_df['abs_ret_3'] > THRESH).values, eval_df)
    hour_big = fit_df.groupby('hour')['y'].mean()
    out['Usually-big hour of day'] = score((eval_df['hour'].map(hour_big).fillna(0) > 0.5).values, eval_df)
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m.fit(fit_df[['vol_24']], fit_df['y'].astype(int))
    out['Logistic on recent volatility only'] = score(m.predict(eval_df[['vol_24']]), eval_df)
    return out


def describe(g):
    cols = [f for f, m in zip(FEATS, g['mask']) if m]
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items() if k != 'mask'} | {'features': cols}


def fmt(name, r):
    return (f'  {name:<38} balanced acc {r["bacc"]:.3f} | says BIG {r["said_big_share"]:5.1%} of hours '
            f'| avg move when BIG {r["avg_move_said_big"]:.3%} vs QUIET {r["avg_move_said_quiet"]:.3%}')


def main():
    ticker, raw = load_hourly()
    data = build_data(raw)
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    train = data.iloc[:i1 - HORIZON]      # drop rows whose label overlaps the next block
    val = data.iloc[i1:i2 - HORIZON]
    test = data.iloc[i2:]
    print(f'Ticker: {ticker} | hourly rows: {n} | {data.index[0]} to {data.index[-1]}')
    print(f'Train {len(train)} | Validation {len(val)} | Test {len(test)}')
    print(f'Share of BIG hours: train {train["y"].mean():.1%} | validation {val["y"].mean():.1%} '
          f'| test {test["y"].mean():.1%}')
    print('Chance level for balanced accuracy: 50.0%\n', flush=True)

    all_rows, elites, history = [], [], []
    population = [random_genome() for _ in range(N_GEN0)]

    for gen in range(N_GEN + 1):
        new = population if gen == 0 else [mutate(elites[int(RNG.integers(len(elites)))][1])
                                           for _ in range(N_CHILD)]
        scored = []
        for i, g in enumerate(new):
            try:
                res = evaluate(g, train, val)
            except Exception:  # a broken setup is simply discarded
                continue
            scored.append((res['bacc'], g, res))
            all_rows.append({'gen': gen, 'id': i, 'kind': g['kind'], **res,
                             'genome': json.dumps(describe(g))})

        pool = elites + scored
        pool.sort(key=lambda t: t[0], reverse=True)
        elites = pool[:N_ELITE]
        best_b, best_g, best_r = elites[0]
        new_b = [b for b, _, _ in scored]
        med = float(np.median(new_b)) if new_b else float('nan')
        history.append({'gen': gen, 'best_val_bacc': best_b, 'median_new_val_bacc': med,
                        'best_kind': best_g['kind'], 'best_features': best_r['n_features']})
        print(f'Gen {gen:2d} | best validation balanced accuracy {best_b:.3f} '
              f'| median of new strategies {med:.3f} | best kind {best_g["kind"]} '
              f'| features {best_r["n_features"]}', flush=True)

    champ_b, champ_g, champ_r = elites[0]
    fit_all = pd.concat([train, val])
    test_res = evaluate(champ_g, fit_all, test)
    base_val = baselines(train, val)
    base_test = baselines(fit_all, test)

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, f'{PREFIX}_all_runs.csv'), index=False)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, f'{PREFIX}_generations.csv'), index=False)
    with open(os.path.join(OUT_DIR, f'{PREFIX}_champion.json'), 'w', encoding='utf-8') as fh:
        json.dump({'champion': describe(champ_g), 'validation': champ_r, 'test': test_res,
                   'baselines_validation': base_val, 'baselines_test': base_test}, fh, indent=2)

    print('\nChampion (chosen on validation):')
    print(json.dumps(describe(champ_g), indent=2))
    print('\nVALIDATION:')
    print(fmt('Evolved champion', champ_r))
    for k, r in base_val.items():
        print(fmt(k, r))
    print(f'\nTEST (last 15% of hours, {test.index[0].date()} to {test.index[-1].date()}, used once):')
    print(fmt('Evolved champion', test_res))
    for k, r in base_test.items():
        print(fmt(k, r))
    print(f'\nResults saved in: {OUT_DIR}')


if __name__ == '__main__':
    main()
