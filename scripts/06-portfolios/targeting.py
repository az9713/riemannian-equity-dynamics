"""Run python scripts/06-portfolios/targeting.py to verify, or add --write to regenerate the three ledgers."""
import sys
import numpy as np
import pandas as pd
from allocation import root, stocks, models, windows, geodesic, fields, tri, inference

data = pd.read_csv(root / '06-portfolios' / 'allocation-inputs.csv')
assert len(data)==120 and data.month.is_unique
assert data.origin.iloc[1:].tolist()==data.end.iloc[:-1].tolist()
assert (data.rate_date<=data.origin).all() and (data.origin<data.trade).all()
assert (data.trade<data.end).all()


def forecasts():
    out = {}
    u = np.ones(7)/7
    for month,g in windows[windows.kind!='target'].groupby('month'):
        mats = {}
        for _,r in g.iterrows():
            assert r.origin==data.loc[data.month==month,'origin'].item()
            a = np.zeros((8,8))
            a[tri] = r[fields].to_numpy(float)
            a[tri[::-1]] = a[tri]
            mats[r.kind] = a[:7,:7]
        mats['geodesic'] = geodesic(mats['long'],mats['recent'])
        mats['arithmetic'] = .75*mats['long']+.25*mats['recent']
        for model,f in mats.items():
            assert np.linalg.eigvalsh(f).min()>0
            out[month,model] = np.sqrt(u@f@u)
        assert out[month,'geodesic'] <= out[month,'arithmetic']+1e-12
    return out


def simulate():
    sigmas = forecasts()
    rows = []
    for target in [15,10,20,25]:
        for model in models:
            old = np.zeros(7)
            for r in data.itertuples():
                pre = np.array([getattr(r,'before_'+t) for t in stocks])
                post = np.array([getattr(r,'after_'+t) for t in stocks])
                days = (pd.Timestamp(r.end)-pd.Timestamp(r.origin)).days
                first = (pd.Timestamp(r.trade)-pd.Timestamp(r.origin)).days
                rf = r.annual_pct/100*days/365
                early = rf*first/days
                late = (1+rf)/(1+early)-1
                opening = 1+old@pre+(1-old.sum())*early
                drift = old*(1+pre)/opening
                sigma = sigmas.get((r.month,model),np.nan)
                if model!='equal':
                    assert sigma>0
                exposure = 1. if model=='equal' else min(1.,target/100/sigma)
                w = np.full(7,exposure/7)
                ending = 1+w@post+(1-exposure)*late
                row = dict(target=target,month=r.month,model=model,rf=rf,sigma=sigma,
                           exposure=exposure,pretrade=drift.sum(),opening=opening,ending=ending)
                for bp in [0,10,25,50]:
                    q = 1.
                    for _ in range(10):
                        traded = abs(q*w-drift).sum()
                        q = 1-traded*bp/10000
                    assert abs(q+abs(q*w-drift).sum()*bp/10000-1)<1e-12
                    if bp==10:
                        row['traded'] = traded
                    row['net_'+str(bp)] = opening*q*ending-1
                rows.append(row)
                old = w*(1+post)/ending
                assert old.min()>=0 and old.sum()<=1+1e-12
    return pd.DataFrame(rows)


def summarize(ledger):
    rows = []
    for (target,model),g in ledger.groupby(['target','model'],sort=False):
        assert len(g)==120
        for bp in [0,10,25,50]:
            r = g['net_'+str(bp)].values
            excess = r-g.rf.values
            wealth = np.r_[1.,(1+r).cumprod()]
            yearly = r.reshape(10,12).std(axis=1,ddof=1)*np.sqrt(12)
            rows.append(dict(target=target,model=model,bp=bp,exposure=g.exposure.mean(),
                             capped=int((g.exposure==1).sum()),traded_10bp=g.traded.sum()/10,
                             cagr=wealth[-1]**.1-1,vol=r.std(ddof=1)*np.sqrt(12),
                             tracking=np.abs(yearly-target/100).mean(),
                             sharpe=np.sqrt(12)*excess.mean()/excess.std(ddof=1),
                             drawdown=(wealth/np.maximum.accumulate(wealth)-1).min()))
    return pd.DataFrame(rows)


def test(ledger,summary):
    base = ledger.query('target==15')
    previous = pd.read_csv(root / '06-portfolios' / 'allocation-ledger.csv')
    for bp in [0,10,25,50]:
        col = 'net_'+str(bp)
        np.testing.assert_allclose(base.query("model=='equal'")[col],
                                   previous.query("model=='equal'")[col],atol=1e-12)
    # The shared inference engine computes other statistics as well.
    # Retain only the six Sharpe tests and adjust within that family.
    result = inference(base).query("metric=='sharpe'").reset_index(drop=True)
    s = summary.query('target==15 and bp==10').set_index('model').sharpe
    np.testing.assert_allclose(result.gain,s.geodesic-s.loc[result.control].values,atol=1e-12)
    order = np.argsort(result.p6.to_numpy())
    result.loc[order,'holm'] = np.minimum(1,np.maximum.accumulate(
        result.p6.to_numpy()[order]*np.arange(6,0,-1)))
    return result


if __name__=='__main__':
    ledger = simulate()
    summary = summarize(ledger)
    tests = test(ledger,summary)
    for name,frame in [('ledger',ledger),('summary',summary),('tests',tests)]:
        path = root / '06-portfolios' / f'targeting-{name}.csv'
        if '--write' in sys.argv:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(summary.query('target==15 and bp==10').round(6).to_string(index=False))
    print(tests.round(6).to_string(index=False))
