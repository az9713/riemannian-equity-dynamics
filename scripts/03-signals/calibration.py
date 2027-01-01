"""Expanding-window comparison. Run python scripts/03-signals/calibration.py with NumPy and pandas.
Optional argument: path to SPY.csv with date and SPY split-adjusted close columns.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
output = root / '03-signals' / 'calibration-tests.csv'
data = pd.read_csv(root / '03-signals' / 'jacobi-tests.csv').sort_values(['year','ticker']).reset_index(drop=True)
year = data.year.to_numpy()
assert len(data) == 150 and not data.duplicated(['ticker','year']).any()
assert (data.origin.str[:4].astype(int) == year-1).all()
assert (data.endpoint.str[:4].astype(int) == year).all()
rebuild = len(sys.argv) == 2
if rebuild:
    prices = pd.read_csv(sys.argv[1], index_col='date').sort_index().SPY
    closes = prices.groupby(prices.index.str[:4].astype(int)).last()
    assert list(closes.loc[1993:2025].index) == list(range(1993,2026))
    market = np.log(closes.loc[1993:2025]).diff().dropna()
    market.rename('log_return').rename_axis('year').to_csv(root / '02-returns' / 'market-annual.csv',lineterminator='\n')
else:
    stored = pd.read_csv(output)
    market = pd.read_csv(root / '02-returns' / 'market-annual.csv', index_col='year').log_return
assert list(market.index) == list(range(1994,2026))
anchor = np.array([market.loc[1994:y-1].median() for y in year])
check = pd.read_csv(root / '02-returns' / 'price-tests.csv').sort_values(['year','ticker'])
np.testing.assert_allclose(anchor[year >= 2022],check.market,atol=1e-10)


def matrix(key):
    a,b,c = (data[key+'_'+k].to_numpy() for k in ('stock','cross','market'))
    return np.stack([a,b,b,c],axis=1).reshape(-1,2,2)


def power(x, p):
    vals, vecs = np.linalg.eigh(x)
    assert vals.min() > 0
    return (vecs * (vals ** np.asarray(p).reshape(-1,1))[:,None,:]) @ vecs.transpose(0,2,1)


def col(x):
    return np.asarray(x).reshape(-1,1,1)


A, B, Z = map(matrix, ('recent','long','target'))
W, m, truth = (data[k].to_numpy() for k in ('weight','analog','truth'))
R, L = power(B,.5), power(B,-.5)
relative = L @ A @ L
scale = np.sqrt(np.linalg.det(relative))
shape = relative / col(scale)
target_root = power(Z,-.5)


def split(k, h):
    return col(scale**k) * (R @ power(shape,h) @ R)


def losses(F):
    logeig = np.log(np.linalg.eigvalsh(target_root @ F @ target_root))
    return np.linalg.norm(logeig,axis=1)


def linear(w):
    return col(w)*A + col(1-w)*B


def adjust(q):
    return q*W/(1-q+q*W)


grid = np.arange(5)/4
pairs = [(k,h) for k in grid for h in grid]
price_grid = np.array([np.abs(anchor+q*(m-anchor)-truth) for q in grid])
risk_grid = np.array([losses(split(k,h)) for k,h in pairs])
linear_grid = np.array([losses(linear(q)) for q in grid])
rows = data[['ticker','year','origin','endpoint']].copy()
rows['market'] = anchor
for y in sorted(set(year[year >= 2012])):
    past, now = year < y, year == y
    assert data.endpoint[past].max() <= data.origin[now].min()
    # All rows in a test year share one decision. Scores for that year stay masked.
    def pick(errors):
        return errors[:,past].mean(axis=1).argmin()
    k,h = pairs[pick(risk_grid)]
    rows.loc[now,['train_count','price_q','linear_q','scale_q','shape_q']] = [
        past.sum(), grid[pick(price_grid)], grid[pick(linear_grid)], k, h]

p, a, k, h = (rows[x].fillna(0).to_numpy() for x in ('price_q','linear_q','scale_q','shape_q'))
for name, pred, F in [
        ('original',W*m,linear(W)),
        ('common',data.common_weight.to_numpy()*m,linear(data.common_weight.to_numpy())),
        ('fixed',.25*m,linear(.25)),
        ('adjusted',adjust(.25)*m,linear(adjust(.25))),
        ('baseline',anchor,B),
        ('market25',anchor+.25*(m-anchor),split(.25,.25)),
        ('simple',anchor,split(.25,.25)),
        ('fitted',anchor+p*(m-anchor),linear(a)),
        ('split',anchor+p*(m-anchor),split(k,h)),
        ('hybrid',anchor+adjust(p)*(m-anchor),split(k,adjust(h)))]:
    rows[name+'_return'] = pred
    rows[name+'_price'] = np.abs(truth-pred)
    rows[name+'_volatility'] = 100*np.sqrt(F[:,0,0])
    rows[name+'_vol'] = np.abs(rows[name+'_volatility']-data.realized_vol)
    rows[name+'_cov'] = losses(F)

for method, ref in [('original','jacobi'),('common','common'),('fixed','blend')]:
    for metric in ('price','vol','cov'):
        np.testing.assert_allclose(rows[method+'_'+metric],data[ref+'_'+metric+'_error'],atol=1e-9)
np.testing.assert_allclose(rows.market25_return[year>=2022],check.regularized,atol=1e-9)
np.testing.assert_allclose(split(1,1), A, atol=1e-9)
rows = rows[year>=2012].reset_index(drop=True)
if rebuild:
    rows.to_csv(output,index=False,lineterminator='\n')
else:
    pd.testing.assert_frame_equal(rows, stored,check_dtype=False,atol=1e-9,rtol=1e-9)
for lo,hi in [(2012,2021),(2022,2026)]:
    group = rows[rows.year.between(lo,hi)]
    print(lo,hi,len(group),'price, volatility, covariance')
    for field in group.filter(regex='_price$'):
        name = field[:-6]
        print(name,*[round(float(group[name+'_'+k].mean()),6) for k in ('price','vol','cov')])
print(rows.groupby('year')[['train_count','price_q','linear_q','scale_q','shape_q']].first())
