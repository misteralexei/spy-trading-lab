"""
Evolutionary search for a gold direction model (hourly bars, price and date only).

Task: from features known at the close of hour t, predict the move over the next 3 hours:
  UP        if the return is above +0.2%
  DOWN      if the return is below -0.2%
  SIDEWAYS  otherwise

Method:
  Generation 0: 1000 random strategies (logistic regression, LightGBM, or a small neural network,
                each with a random feature set and random settings).
  Generations 1-10: keep the 10 best, make 200 mutated copies of them, keep the best 10 again.
  Selection uses VALIDATION data only (the 2nd block of time). The final champion is tested once
  on the last block of time, which was never used for selection.

Run:  python gold_evolution.py            (full run)
      python gold_evolution.py --smoke    (tiny quick check)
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
THRESH = 0.002     # 0.2% move in 3 hours counts as UP or DOWN
HORIZON = 3        # hours ahead
COST = 0.0003      # cost per change of position (0.03%)
RNG = np.random.default_rng(7)

FEATS = ['ret_1', 'ret_3', 'ret_6', 'ret_12', 'ret_24', 'ma_ratio_12', 'ma_ratio_48',
         'vol_24', 'rsi_14', 'vol_chg_12', 'hour', 'weekday']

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
    c = df['Close']
    f = pd.DataFrame(index=df.index)
    for n in [1, 3, 6, 12, 24]:
        f[f'ret_{n}'] = c.pct_change(n)
    for n in [12, 48]:
        f[f'ma_ratio_{n}'] = c / c.rolling(n).mean() - 1
    f['vol_24'] = c.pct_change().rolling(24).std()
    d = c.diff()
    g = d.clip(lower=0).rolling(14).mean()
    l = (-d.clip(upper=0)).rolling(14).mean()
    f['rsi_14'] = 100 - 100 / (1 + g / l)
    f['vol_chg_12'] = df['Volume'].pct_change(12)
    f['hour'] = df.index.hour
    f['weekday'] = df.index.day_of_week

    fwd = c.shift(-HORIZON) / c - 1
    y = pd.Series(np.select([fwd > THRESH, fwd < -THRESH], [2, 0], default=1), index=df.index)
    y[fwd.isna()] = np.nan
    nb = c.pct_change().shift(-1)  # return of the next hour, used for the PnL check

    data = f.assign(y=y, nb=nb).replace([np.inf, -np.inf], np.nan).dropna()
    return data


def random_value(k):
    lo, hi = RANGES[k]
    if k in INTS:
        return int(RNG.integers(lo, hi + 1))
    if k in LOG_SCALE:
        return float(math.exp(RNG.uniform(math.log(lo), math.log(hi))))
    return float(RNG.uniform(lo, hi))


def random_genome():
    mask = [bool(x) for x in (RNG.random(len(FEATS)) < 0.6)]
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
        if RNG.random() < 0.1:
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


def evaluate(g, fit_df, eval_df):
    cols = [f for f, m in zip(FEATS, g['mask']) if m]
    m = make_model(g).fit(fit_df[cols], fit_df['y'].astype(int))
    pred = m.predict(eval_df[cols])
    pos = pd.Series(np.select([pred == 2, pred == 0], [1, -1], default=0), index=eval_df.index)
    turnover = pos.diff().abs().fillna(pos.abs())
    pnl = float((pos * eval_df['nb'] - COST * turnover).sum())
    return {
        'bacc': float(balanced_accuracy_score(eval_df['y'], pred)),
        'acc': float((pred == eval_df['y']).mean()),
        'pnl_sum': pnl,
        'sideways_share': float((pred == 1).mean()),
        'n_features': len(cols),
    }


def describe(g):
    cols = [f for f, m in zip(FEATS, g['mask']) if m]
    return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in g.items() if k != 'mask'} | {'features': cols}


def main():
    ticker, raw = load_hourly()
    data = build_data(raw)
    n = len(data)
    i1, i2 = int(0.70 * n), int(0.85 * n)
    train = data.iloc[:i1 - HORIZON]      # drop the last rows whose label overlaps the next block
    val = data.iloc[i1:i2 - HORIZON]
    test = data.iloc[i2:]
    print(f'Ticker: {ticker} | hourly rows: {n} | {data.index[0]} to {data.index[-1]}')
    print(f'Train {len(train)} | Validation {len(val)} | Test {len(test)}')
    dist = data['y'].value_counts(normalize=True).sort_index()
    print(f'Label shares: DOWN {dist.get(0, 0):.1%} | SIDEWAYS {dist.get(1, 0):.1%} | UP {dist.get(2, 0):.1%}')
    print('Chance level for balanced accuracy: 33.3%\n')

    all_rows = []
    population = [random_genome() for _ in range(N_GEN0)]
    elites = []
    history = []

    for gen in range(N_GEN + 1):
        if gen == 0:
            new = population
        else:
            new = [mutate(elites[int(RNG.integers(len(elites)))][1]) for _ in range(N_CHILD)]

        scored = []
        for i, g in enumerate(new):
            try:
                res = evaluate(g, train, val)
            except Exception as e:  # a broken setup is simply discarded
                continue
            scored.append((res['bacc'], g, res))
            all_rows.append({'gen': gen, 'id': i, 'kind': g['kind'], **res,
                             'genome': json.dumps(describe(g))})

        pool = elites + [(b, g, r) for b, g, r in scored]
        pool.sort(key=lambda t: t[0], reverse=True)
        elites = pool[:N_ELITE]

        best_b, best_g, best_r = elites[0]
        new_b = [b for b, _, _ in scored]
        med = float(np.median(new_b)) if new_b else float('nan')
        history.append({'gen': gen, 'best_val_bacc': best_b, 'median_new_val_bacc': med,
                        'best_kind': best_g['kind'], 'best_features': best_r['n_features']})
        print(f'Gen {gen:2d} | best validation balanced accuracy {best_b:.3f} '
              f'| median of new strategies {med:.3f} | best kind {best_g["kind"]} '
              f'| features {best_r["n_features"]}')

    champ_b, champ_g, champ_r = elites[0]
    test_res = evaluate(champ_g, pd.concat([train, val]), test)
    buy_hold = float(test['nb'].sum())

    pd.DataFrame(all_rows).to_csv(os.path.join(OUT_DIR, 'gold_evolution_all_runs.csv'), index=False)
    pd.DataFrame(history).to_csv(os.path.join(OUT_DIR, 'gold_evolution_generations.csv'), index=False)
    with open(os.path.join(OUT_DIR, 'gold_evolution_champion.json'), 'w', encoding='utf-8') as fh:
        json.dump({'champion': describe(champ_g), 'validation': champ_r, 'test': test_res}, fh, indent=2)

    print('\nChampion (chosen on validation):')
    print(json.dumps(describe(champ_g), indent=2))
    print(f'Validation: balanced accuracy {champ_r["bacc"]:.3f} | accuracy {champ_r["acc"]:.3f} '
          f'| PnL sum {champ_r["pnl_sum"]:+.2%}')
    print(f'TEST (last 15% of hours, {test.index[0].date()} to {test.index[-1].date()}, used once): '
          f'balanced accuracy {test_res["bacc"]:.3f} '
          f'| accuracy {test_res["acc"]:.3f} | PnL sum {test_res["pnl_sum"]:+.2%}')
    print(f'Buy-and-hold sum on the same test hours: {buy_hold:+.2%}')
    print(f'Results saved in: {OUT_DIR}')


if __name__ == '__main__':
    main()
