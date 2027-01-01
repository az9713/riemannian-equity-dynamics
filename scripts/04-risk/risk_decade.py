"""python scripts/04-risk/risk_decade.py [--build DIRECTORY] [--write]. NumPy and pandas."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
names = 'AAPL AMZN GOOGL META MSFT NVDA TSLA SPY'.split()
tri = np.triu_indices(8)
fields = [names[i]+'_'+names[j] for i,j in zip(*tri)]
controls = ['arithmetic','recent','long','exponential','garch']
metrics = ['vol','stein','qlike','cross','distance','pair_vol','pair_stein']


def constant_correlation(past,horizon):
    from scipy.signal import lfilter
    v = np.mean(past**2,axis=0)
    z = past**2/v
    best = np.full(len(v),np.inf)
    standardized = np.empty_like(past)
    future = np.empty((horizon,len(v)))
    for persistence in (.50,.70,.80,.85,.90,.925,.95,.975,.99,.995):
        for a in np.arange(13)*.025:
            # Normalized conditional variance minus one, starting at zero.
            b = persistence-a
            diff = lfilter([a],[1,-b],z-1,axis=0)
            hist = 1+np.vstack([np.zeros(len(v)),diff[:-1]])
            assert hist.min()>0
            score = (np.log(hist)+z/hist).sum(axis=0)
            take = score<best
            if take.any():
                best[take] = score[take]
                standardized[:,take] = past[:,take]/np.sqrt(v[take]*hist[:,take])
                future[:,take] = v[take]*(1+persistence**np.arange(horizon)[:,None]*diff[-1,take])
    corr = np.corrcoef(standardized,rowvar=False)
    sd = np.sqrt(future)
    return corr*(sd.T@sd/horizon)


def build(folder):
    prices = pd.concat([pd.read_csv(folder/(t+'.csv'),index_col='date')[t]
                        for t in names],axis=1).sort_index().loc['2013-01-01':'2026-12-31']
    assert prices.index.is_unique and (prices>0).all().all()
    returns = np.log(prices).diff().iloc[1:]
    rows = []
    weights = .94**np.arange(755,-1,-1)
    weights /= weights.sum()
    for month,g in returns.loc['2017-01-01':].groupby(lambda x:x[:7]):
        past = returns.loc[returns.index<g.index[0]].tail(756)
        assert len(past)==756 and past.index[-1]<g.index[0]
        mats = dict(recent=past.tail(63).cov().values,long=past.cov().values,
                    garch=constant_correlation(past.values,21),
                    exponential=(past.values.T*weights)@past.values,target=g.cov().values)
        for key,v in mats.items():
            rows.append(dict(month=month,origin=past.index[-1],first=g.index[0],end=g.index[-1],
                             sessions=len(g),kind=key,**dict(zip(fields,252*v[tri]))))
    return pd.DataFrame(rows)


def power(a,p):
    val,vec = np.linalg.eigh(a)
    assert val.min()>0
    return (vec*val**p)@vec.T


def geodesic(long,recent,w=.25):
    h,l = power(long,.5),power(long,-.5)
    return h@power(l@recent@l,w)@h


def scores(f,y):
    l = power(f,-.5)
    eig = np.linalg.eigvalsh(l@y@l)
    assert eig.min()>0
    stein = (eig-1-np.log(eig)).mean()
    # Independent trace/log determinant identity.
    check = (np.trace(np.linalg.solve(f,y))-np.linalg.slogdet(y)[1]+np.linalg.slogdet(f)[1])/len(f)-1
    assert abs(stein-check)<1e-9
    return stein,np.linalg.norm(np.log(eig))


def replay(inputs):
    rows = []
    assert sorted(inputs.month.unique())==pd.period_range('2017-01','2026-12',freq='M').astype(str).tolist()
    for month,g in inputs.groupby('month'):
        assert len(g)==5 and g.kind.is_unique
        assert g[['origin','first','end','sessions']].nunique().eq(1).all()
        assert (g.origin<g['first']).all() and (g['first'].str[:7]==month).all()
        mats = {}
        for _,r in g.iterrows():
            a = np.zeros((8,8))
            a[tri] = r[fields].to_numpy(dtype=float)
            a[tri[::-1]] = a[tri]
            assert np.linalg.eigvalsh(a).min()>0
            mats[r.kind] = a
        long,recent,y = (mats[k] for k in ['long','recent','target'])
        mats['arithmetic'] = .75*long+.25*recent
        cut = np.s_[:7,:7]
        geo = geodesic(long[cut],recent[cut])
        np.testing.assert_allclose(geo,geodesic(recent[cut],long[cut],.75),atol=1e-10)
        assert np.linalg.eigvalsh(mats['arithmetic'][cut]-geo).min()>-1e-10
        for k in ['geodesic']+controls:
            f = geo if k=='geodesic' else mats[k][cut]
            target = y[cut]
            stein,dist = scores(f,target)
            off = np.triu_indices(7,1)
            row = dict(month=month,method=k,stein=stein,distance=dist,
                       cross=np.abs((f-target)[off]).mean())
            v,t = np.diag(f),np.diag(target)
            errors = 100*np.abs(np.sqrt(v)-np.sqrt(t))
            row['vol'] = errors.mean()
            row['qlike'] = (t/v-1-np.log(t/v)).mean()
            pair = []
            for i,s in enumerate(names[:7]):
                ix = np.ix_([i,7],[i,7])
                pf = geodesic(long[ix],recent[ix]) if k=='geodesic' else mats[k][ix]
                pair.append([100*abs(np.sqrt(pf[0,0])-np.sqrt(t[i])),scores(pf,y[ix])[0]])
                row[s+'_forecast'] = 100*np.sqrt(v[i])
                row[s+'_actual'] = 100*np.sqrt(t[i])
            row['pair_vol'],row['pair_stein'] = np.mean(pair,axis=0)
            rows.append(row)
    return pd.DataFrame(rows)


def inference(d):
    losses = {k:g.set_index('month')[metrics].sort_index() for k,g in d.groupby('method')}
    rows = []
    for b in controls:
        for metric in metrics:
            x = losses[b][metric]-losses['geodesic'][metric]
            assert len(x)==120 and x.notna().all()
            rows.append(dict(control=b,metric=metric,baseline=losses[b][metric].mean(),
                             manifold=losses['geodesic'][metric].mean(),gap=x.mean(),
                             wins=int((x>0).sum())))
    table = pd.DataFrame(rows)
    gaps = np.column_stack([(losses[b]-losses['geodesic']).values for b in controls])
    obs = gaps.mean(axis=0)
    centered = gaps-obs
    # Every bootstrap draw uses identical blocks across all methods and stocks.
    for block in (3,6,12):
        rng = np.random.default_rng(9713)
        sums = sum(np.roll(centered,-j,axis=0) for j in range(block))
        draws = []
        for _ in range(100):
            idx = rng.integers(120,size=(1000,120//block))
            draws.append(sums[idx].sum(axis=1)/120)
        e = np.vstack(draws)
        p = (1+(e>=obs-1e-14).sum(axis=0))/100001
        table['p'+str(block)] = p
        if block==6:
            table['lower'],table['upper'] = obs-np.quantile(e,[.975,.025],axis=0)
            table['p_reverse'] = (1+(e<=obs+1e-14).sum(axis=0))/100001
            for primary in [True,False]:
                ids = np.flatnonzero(table.metric.isin(['vol','stein']).values==primary)
                order = ids[np.argsort(p[ids])]
                table.loc[order,'holm'] = np.minimum(1,np.maximum.accumulate(
                    p[order]*np.arange(len(order),0,-1)))
    return table


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    source = root / '04-risk' / 'risk-decade-inputs.csv'
    if args.build:
        data = build(args.build)
        if args.write:
            data.to_csv(source,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(data,pd.read_csv(source))
    forecasts = replay(pd.read_csv(source))
    results = inference(forecasts)
    for name,frame in [('tests',forecasts),('results',results)]:
        path = root / '04-risk' / ('risk-decade-'+name+'.csv')
        if args.write:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(results.round(6).to_string(index=False))
