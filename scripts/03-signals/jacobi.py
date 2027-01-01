"""Run python scripts/03-signals/jacobi.py to replay published inputs, or add a daily CSV directory to rebuild."""
import csv
import sys
from pathlib import Path
from statistics import mean
from math import acosh, sqrt, sinh, log, log1p, isclose

ROOT = Path(__file__).resolve().parents[2] / 'data'
OUT = ROOT / '03-signals' / 'jacobi-tests.csv'
H = ('stock', 'cross', 'market')


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def build(folder, history):
    import pandas as pd
    import numpy as np
    rows = []
    for ticker in sorted({key[0] for key in history}):
        prices = pd.concat([pd.read_csv(folder / (t + '.csv'), index_col=0)[t]
                            for t in (ticker, 'SPY')], axis=1).sort_index()
        returns = np.log(prices).diff().dropna()
        for t, year in sorted(history):
            if t != ticker:
                continue
            start, end = [returns.loc[:str(y)+'-12-31'].index[-1] for y in (year-1, year)]
            assert start[:7] == str(year-1)+'-12' and end[:7] == str(year)+'-12'
            row = dict(ticker=t, year=year, origin=start, endpoint=end)
            assert isclose(prices.loc[end,t]/prices.loc[start,t]-1,
                           float(history[t,year]['actual']), abs_tol=1e-8)
            for key, date, n in [('recent', start, 63), ('long', start, 756), ('target', end, 63)]:
                window = returns.loc[:date].tail(n)
                assert len(window) == n and (key != 'target' or window.index[0] > start)
                c = window.cov().values * 252
                row.update(zip([key+'_'+k for k in H], [c[0,0], c[0,1], c[1,1]]))
            rows.append(row)
    return rows


def matrix(row, key):
    return tuple(float(row[key+'_'+k]) for k in H)


def det(c):
    x, y, z = c
    assert x > 0 and x*z > y*y
    return x*z-y*y


def radius(a, b):
    # Half the determinant-normalized relative trace is cosh(shape distance / sqrt(2)).
    x, y, z = a
    p, q, r = b
    return acosh(max(1., (x*r+z*p-2*y*q)/(2*sqrt(det(a)*det(b)))))


def distance(a, b):
    return sqrt(2*radius(a,b)**2 + 0.5*log(det(a)/det(b))**2)


def features(row):
    h = radius(matrix(row, 'recent'), matrix(row, 'long'))
    return sqrt(2)*h, (h/sinh(h))**2 if h else 1.


def replay(rows, history):
    weights = {}
    for row in rows:
        s, w = features(row)
        weights.setdefault(row['origin'], []).append(w)
    for row in rows:
        t, y = row['ticker'], int(row['year'])
        a, b = matrix(row, 'recent'), matrix(row, 'long')
        s, w = features(row)
        m = mean(weights[row['origin']])
        analog = log1p(float(history[t,y]['estimate']))
        result = dict(shape_distance=s, weight=w, common_weight=m, analog=analog)
        predictions = {}
        for name, k in [('flat',1.), ('jacobi',w), ('common',m), ('blend',.25), ('anchor',0.)]:
            f = tuple(k*x+(1-k)*z for x,z in zip(a,b))
            predictions[name] = (k*analog, f)
        truth = log1p(float(history[t,y]['actual']))
        target = matrix(row, 'target')
        result.update(truth=truth, realized_vol=100*sqrt(target[0]))
        for name, (pred, f) in predictions.items():
            result[name+'_return'] = pred
            result[name+'_vol'] = 100*sqrt(f[0])
            result[name+'_price_error'] = abs(pred-truth)
            result[name+'_vol_error'] = abs(result[name+'_vol']-result['realized_vol'])
            result[name+'_cov_error'] = distance(f,target)
        yield row, result


if __name__ == '__main__':
    hist = {(r['ticker'],int(r['year'])):r for r in read(ROOT / '02-returns' / 'historical-tests.csv')}
    rebuild = len(sys.argv) == 2
    data = build(Path(sys.argv[1]), hist) if rebuild else read(OUT)
    assert len(data) == len(hist) == len({(r['ticker'], int(r['year'])) for r in data})
    scored = []
    for row, result in replay(data, hist):
        if not rebuild:
            for key, value in result.items():
                assert isclose(float(row[key]),value,abs_tol=1e-10), (row['ticker'],row['year'],key)
        scored.append({**row, **result})
    if rebuild:
        with OUT.open('w', newline='', encoding='utf8') as f:
            writer = csv.DictWriter(f, fieldnames=list(scored[0]), lineterminator='\n')
            writer.writeheader()
            writer.writerows(scored)
    for lo, hi in [(2022,2026),(1997,2021)]:
        sample = [r for r in scored if lo <= int(r['year']) <= hi]
        print(lo,hi,len(sample),'price, volatility, covariance')
        for method in ('flat','jacobi','common','blend','anchor'):
            print(method, *[round(mean(r[method+'_'+k+'_error'] for r in sample),6)
                            for k in ('price','vol','cov')])
