"""python scripts/06-portfolios/allocation.py [--build DIRECTORY] [--write]. Uses risk_decade.py."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
import sys

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '04-risk'))
from risk_decade import root, names, controls, geodesic, tri, fields

stocks = names[:7]
models = ['geodesic',*controls,'equal']
windows = pd.read_csv(root / '04-risk' / 'risk-decade-inputs.csv')


def build(folder):
    yields = {}
    for year in range(2016,2027):
        tree = ET.parse(folder/f'treasury_{year}.txt')
        for entry in tree.findall('.//{*}entry'):
            date = entry.find('.//{*}NEW_DATE').text[:10]
            yields[date] = float(entry.find('.//{*}BC_1MONTH').text)
    prices = {}
    for t in stocks:
        raw = json.loads((folder/f'alloc_{t}.txt').read_bytes())['chart']['result'][0]
        dates = pd.to_datetime(raw['timestamp'],unit='s').strftime('%Y-%m-%d')
        assert dates.is_unique and raw['meta']['symbol']==t
        prices[t] = pd.Series(raw['indicators']['adjclose'][0]['adjclose'],index=dates)
        close = pd.read_csv(folder/f'{t}.csv',index_col='date')[t]
        np.testing.assert_allclose(close.loc[dates],raw['indicators']['quote'][0]['close'],
                                   rtol=0,atol=1e-6)
    prices = pd.DataFrame(prices).sort_index()
    assert (prices>0).all().all()
    rows = []
    for r in windows.query("kind=='long'").itertuples():
        idx = prices.loc[r.origin:r.end].index
        assert len(idx)==r.sessions+1 and idx[1]==r.first and idx[-1]==r.end
        stamp = max(k for k in yields if k<=r.origin)
        assert (pd.Timestamp(r.origin)-pd.Timestamp(stamp)).days<=5
        row = dict(month=r.month,origin=r.origin,trade=r.first,end=r.end,
                   rate_date=stamp,annual_pct=yields[stamp])
        for prefix,start,end in [('before',r.origin,r.first),('after',r.first,r.end)]:
            for t,v in (prices.loc[end]/prices.loc[start]-1).items():
                row[prefix+'_'+t] = v
        rows.append(row)
    return pd.DataFrame(rows)


def minimum(f):
    # Enumerate faces, returning only a feasible solution satisfying global optimality.
    for size in range(7,0,-1):
        for subset in combinations(range(7),size):
            ids = list(subset)
            v = np.linalg.solve(f[np.ix_(ids,ids)],np.ones(size))
            if v.min()<=0:
                continue
            w = np.zeros(7)
            w[ids] = v/v.sum()
            if (f@w-w@f@w).min()>=-1e-11:
                return w
    raise ValueError('No optimal allocation')


def portfolios():
    out = {}
    # Exclude all realized matrices before generating any allocation.
    for month,g in windows[windows.kind!='target'].groupby('month'):
        mats = {}
        for _,r in g.iterrows():
            a = np.zeros((8,8))
            a[tri] = r[fields].to_numpy(dtype=float)
            a[tri[::-1]] = a[tri]
            mats[r.kind] = a[:7,:7]
        mats['arithmetic'] = .75*mats['long']+.25*mats['recent']
        mats['geodesic'] = geodesic(mats['long'],mats['recent'])
        for k,f in mats.items():
            assert np.linalg.eigvalsh(f).min()>0
            out[month,k] = minimum(f)
        out[month,'equal'] = np.ones(7)/7
    return out


def simulate(data):
    weights = portfolios()
    assert len(data)==120 and len(weights)==840
    assert data.origin.iloc[1:].tolist()==data.end.iloc[:-1].tolist()
    assert (data.rate_date<=data.origin).all() and (data.origin<data.trade).all()
    assert (data.trade<data.end).all()
    rows = []
    for model in models:
        old = np.zeros(7)
        for _,r in data.iterrows():
            w = weights[r.month,model]
            assert w.min()>=0 and abs(w.sum()-1)<1e-10
            pre = r[['before_'+t for t in stocks]].to_numpy(dtype=float)
            post = r[['after_'+t for t in stocks]].to_numpy(dtype=float)
            cash = r.annual_pct/100
            days = (pd.Timestamp(r.end)-pd.Timestamp(r.origin)).days
            first = (pd.Timestamp(r.trade)-pd.Timestamp(r.origin)).days
            rf = cash*days/365
            opening = 1+old@pre+(cash*first/365 if old.sum()==0 else 0)
            drift = old*(1+pre)/opening
            ending = 1+w@post
            row = dict(month=r.month,model=model,rf=rf,**dict(zip(stocks,w)))
            for bp in [0,10,25,50]:
                rate = bp/10000
                fraction = 1.
                for _ in range(10):
                    traded = np.abs(fraction*w-drift).sum()
                    fraction = 1-rate*traded
                assert abs(fraction+rate*np.abs(fraction*w-drift).sum()-1)<1e-12
                row['net_'+str(bp)] = opening*fraction*ending-1
                if bp==10:
                    row['traded'] = traded
            rows.append(row)
            old = w*(1+post)/ending
    return pd.DataFrame(rows)


def stats(data):
    rows = []
    for model,g in data.groupby('model',sort=False):
        for bp in [0,10,25,50]:
            r = g['net_'+str(bp)].values
            excess = r-g.rf.values
            wealth = np.r_[1.,(1+r).cumprod()]
            rows.append(dict(model=model,bp=bp,cagr=wealth[-1]**.1-1,
                             vol=r.std(ddof=1)*np.sqrt(12),
                             sharpe=np.sqrt(12)*excess.mean()/excess.std(ddof=1),
                             drawdown=(wealth/np.maximum.accumulate(wealth)-1).min(),
                             max_weight=g[stocks].max(axis=1).mean(),
                             effective=(1/g[stocks].pow(2).sum(axis=1)).mean(),
                             annual_traded_10bp=g.traded.sum()/10))
    return pd.DataFrame(rows)


def gaps(s):
    # Sums of returns, squared returns, excess returns and squared excess returns.
    r,rr,x,xx = np.moveaxis(s,-2,0)
    vol = np.sqrt(12*(rr-r*r/120)/119)
    sharpe = np.sqrt(12)*x/120/np.sqrt((xx-x*x/120)/119)
    return np.concatenate([vol[...,1:]-vol[...,:1],sharpe[...,:1]-sharpe[...,1:]],axis=-1)


def inference(data):
    r = data.pivot(index='month',columns='model',values='net_10')[models].values
    x = r-data.query("model=='geodesic'").rf.values[:,None]
    moments = np.stack([r,r*r,x,x*x],axis=1)
    obs = gaps(moments.sum(axis=0))
    out = pd.DataFrame(dict(control=models[1:]*2,metric=['vol']*6+['sharpe']*6,gain=obs))
    for b in (3,6,12):
        rng = np.random.default_rng(9713)
        sums = sum(np.roll(moments,-i,axis=0) for i in range(b))
        runs = []
        for _ in range(100):
            starts = rng.integers(120,size=(1000,120//b))
            runs.append(gaps(sums[starts].sum(axis=1)))
        err = np.vstack(runs)-obs
        p = (1+(err>=obs).sum(axis=0))/100001
        out['p'+str(b)] = p
        if b==6:
            out['lower'],out['upper'] = obs-np.quantile(err,[.975,.025],axis=0)
            order = np.argsort(p)
            out.loc[order,'holm'] = np.minimum(1,np.maximum.accumulate(p[order]*np.arange(12,0,-1)))
    return out


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    path = root / '06-portfolios' / 'allocation-inputs.csv'
    if args.build:
        inputs = build(args.build)
        if args.write:
            inputs.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(inputs,pd.read_csv(path))
    ledger = simulate(pd.read_csv(path))
    summary = stats(ledger)
    tests = inference(ledger)
    main = summary[summary.bp==10].set_index('model').loc[models]
    np.testing.assert_allclose(tests.gain,np.r_[main.vol.values[1:]-main.vol.iloc[0],
                                               main.sharpe.iloc[0]-main.sharpe.values[1:]],atol=1e-12)
    for key,frame in [('ledger',ledger),('summary',summary),('tests',tests)]:
        path = root / '06-portfolios' / f'allocation-{key}.csv'
        if args.write:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(main.round(6).to_string())
    print(tests.round(6).to_string(index=False))
