"""Run python scripts/02-returns/revisions.py to verify the published panel. Optional --build DIRECTORY
reconstructs prices from date,TICKER split-adjusted close files and rewrites outputs.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
sources = pd.read_csv(root / '02-returns' / 'revision-sources.csv')
market = pd.read_csv(root / '02-returns' / 'market-annual.csv',index_col='year').log_return
tickers = 'AAPL AMZN GOOGL META MSFT NVDA TSLA'.split()
assert len(sources)==63 and sources.url.is_unique
assert sources.groupby('wave').ticker.apply(list).apply(lambda x:x==tickers).all()
assert (sources.eps>0).all() and (sources.revision_pct>-100).all()


def build(directory):
    prices = pd.concat([pd.read_csv(directory/(t+'.csv'),index_col='date')[t]
                        for t in tickers+['SPY']],axis=1).sort_index()
    assert prices.index.is_unique
    rows = []
    for wave,group in sources.groupby('wave'):
        pos = prices.index.searchsorted(group.published.max(),side='right')
        for lag in (0,7):
            j = pos+lag
            for t in tickers:
                past = prices.iloc[j-63:j+1][[t,'SPY']]
                assert len(past)==64 and not past.isna().any().any()
                c = np.log(past).diff().dropna().cov().values*252
                row = dict(wave=wave,ticker=t,lag=lag,entry=prices.index[j],
                           close=past[t].iloc[-1],stock=c[0,0],cross=c[0,1],market=c[1,1])
                for h in (21,42,63):
                    row['end_'+str(h)] = prices.index[j+h]
                    row['close_'+str(h)] = prices[t].iloc[j+h]
                rows.append(row)
    return pd.DataFrame(rows)


def center(x):
    return x-x.mean()


def norm(d):
    scale = d[np.triu_indices(len(d),1)].mean()
    assert scale>0
    return d/scale


def scalar(x):
    return norm((x[:,None]-x[None,:])**2)


def signals(g):
    P,E = g.close.to_numpy(),g.eps.to_numpy()/np.where((g.ticker=='NVDA') & (g.published<'2024-06-10'),10.,1.)
    change = np.log1p(g.revision_pct.to_numpy()/100)
    old = E/np.exp(change)
    vr = scalar(E/P)+scalar((E-old)/P)
    a,b,c = (g[k].to_numpy() for k in ('stock','cross','market'))
    cov = np.stack([a,b,b,c],axis=1).reshape(-1,2,2)
    e,U = np.linalg.eigh(cov)
    assert e.min()>0
    L = (U*e[:,None,:]**(-.5))@U.transpose(0,2,1)
    eig = np.linalg.eigvalsh(L[:,None]@cov[None,:]@L[:,None])
    affine = (np.log(eig)**2).sum(axis=2)
    np.fill_diagonal(affine,0)
    np.testing.assert_allclose(affine,affine.T,atol=1e-10)
    flat = ((cov[:,None]-cov[None,:])**2).sum(axis=(2,3))
    def smooth(d):
        w = np.exp(-.5*d)
        return center(w@change/w.sum(axis=1))
    return {'drift':np.zeros(len(g)), 'direct':center(change),
            'half':.5*center(change), 'fundamental':smooth(vr),
            'flat':smooth(vr+norm(flat)), 'manifold':smooth(vr+norm(affine))}


def replay(inputs):
    panel = inputs.merge(sources,on=['ticker','wave'],validate='many_to_one')
    assert len(panel)==126 and (panel.published<panel.entry).all()
    frames = []
    for (wave,lag),g in panel.groupby(['wave','lag']):
        assert g.entry.nunique()==1 and sorted(g.ticker)==tickers
        year = int(g.entry.iloc[0][:4])
        base = market.loc[1994:year-1].median()
        offsets = signals(g)
        for h in (21,42,63):
            z = g[['wave','lag','ticker','entry','close']].copy()
            z['sessions'] = h
            for name,v in offsets.items():
                assert abs(v.mean())<1e-12
                z[name] = base*h/252+v
            for name in ('direct','manifold'):
                z[name+'_price'] = z.close*np.exp(z[name])
            z['end'] = g['end_'+str(h)]
            z['actual'] = g['close_'+str(h)]
            z['truth'] = np.log(z.actual/z.close)
            assert (z.end>z.entry).all() and z.end.nunique()==1
            frames.append(z)
    return pd.concat(frames,ignore_index=True)


def report(g,name):
    pred,truth = g[name],g.truth
    price = (pred-truth).abs().mean()
    rel = (pred-g.drift-(truth-g.groupby('wave').truth.transform('mean'))).abs().mean()
    ranks = [z[name].rank().corr(z.truth.rank()) for _,z in g.groupby('wave')] if name!='drift' else [np.nan]
    return price, rel, int((truth*pred>0).sum()), np.mean(ranks)


if __name__=='__main__':
    inp, out = root / '02-returns' / 'revision-inputs.csv', root / '02-returns' / 'revision-tests.csv'
    if len(sys.argv)==3 and sys.argv[1]=='--build':
        build(Path(sys.argv[2])).to_csv(inp,index=False,lineterminator='\n')
        replay(pd.read_csv(inp)).to_csv(out,index=False,lineterminator='\n')
    scores = replay(pd.read_csv(inp))
    pd.testing.assert_frame_equal(scores,pd.read_csv(out),atol=1e-10,rtol=1e-10)
    main = scores.query('lag==0 and sessions==63')
    for name in ['drift','direct','half','fundamental','flat','manifold']:
        print(name, *[round(float(v),6) for v in report(main,name)])
    for pair,g in scores.groupby(['lag','sessions']):
        print(pair,*[round(float(v),6) for n in ['direct','manifold'] for v in report(g,n)[:2]])
