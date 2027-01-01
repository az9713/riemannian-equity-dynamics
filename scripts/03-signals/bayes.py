"""Run python scripts/03-signals/bayes.py to replay, or add --write to regenerate bayes-tests.csv."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
raw = pd.read_csv(root / '03-signals' / 'shrinkage-tests.csv')
assert len(raw)==378 and not raw.duplicated(['entry','ticker','lag','sessions']).any()
assert (raw.entry < raw.end).all()
np.testing.assert_allclose(raw.direct-raw.drift, raw.x, atol=1e-12)
np.testing.assert_allclose(raw.truth-raw.drift, raw.y, atol=1e-12)
np.testing.assert_allclose(raw.half, raw.drift+raw.x/2, atol=1e-12)
specs = {'bayes':(2,1.,1.), 'uniform':(1,1.,1.), 'strong':(8,1.,1.),
         'low_scale':(2,.5,1.), 'high_scale':(2,2.,1.), 'tempered':(2,1.,1/7),
         'cautious':((1,3),1.,1.), 'aggressive':((3,1),1.,1.)}


def decision(past, current_x, horizon, prior=2, scale=1., power=1., cells=2048):
    # The caller supplies only completed outcomes and current signals.
    u = (np.arange(cells)+.5)/cells
    x,y = past.x.to_numpy(),past.y.to_numpy()
    loss = np.abs(y-u[:,None]*x).sum(axis=1)
    shape = 2+power*len(x)
    rate = .10*np.sqrt(horizon/63)*scale+power*loss
    a,b = prior if isinstance(prior,tuple) else (prior,prior)
    logw = (a-1)*np.log(u)+(b-1)*np.log1p(-u)-shape*np.log(rate)
    w = np.exp(logw-logw.max())
    w /= w.sum()
    absolute = np.abs(current_x)
    # Integrate the predictive absolute-loss derivative, then bisect its zero.
    lo,hi = 0.,1.
    if not absolute.any() or (not len(x) and a==b):
        lo=hi=.5
    for _ in range(40 if lo!=hi else 0):
        mid = (lo+hi)/2
        delta = mid-u
        z = (np.abs(delta)/rate)[:,None]*absolute
        slopes = -np.expm1(-shape*np.log1p(z))
        derivative = (w*np.sign(delta)) @ (slopes*absolute).sum(axis=1)
        if derivative>0:
            hi=mid
        else:
            lo=mid
    q05,q95 = np.interp([.05,.95],np.r_[0,w.cumsum()],np.linspace(0,1,cells+1))
    return (lo+hi)/2, w@u, q05, q95


def run(panel, cells=2048):
    frames = []
    for (lag,h),g in panel.groupby(['lag','sessions']):
        for date,z in g.groupby('entry'):
            past = g.loc[g.end<date,['x','y']]
            assert len(past)%7==0 and len(z)==7 and z.train_n.eq(len(past)).all()
            assert abs(z.x.sum())<1e-10
            row = z[['wave','lag','sessions','entry','end','ticker','train_n','close',
                     'drift','x','half','direct','manifold','price_factor','price_fit','truth']].copy()
            for key,args in specs.items():
                lam,avg,q05,q95 = decision(past,z.x.to_numpy(),h,*args,cells=cells)
                row[key+'_factor'] = lam
                row[key] = row.drift+lam*row.x
                if key=='bayes':
                    row['posterior_mean'],row['q05'],row['q95'] = avg,q05,q95
                    row['bayes_price'] = row.close*np.exp(row.bayes)
            row['quarter'] = row.drift+.25*row.x
            row['three_quarters'] = row.drift+.75*row.x
            frames.append(row)
    return pd.concat(frames,ignore_index=True)


def metrics(g,name):
    err = g[name]-g.truth
    peer = err-err.groupby(g.entry).transform('mean')
    return err.abs().mean(),peer.abs().mean(),np.sqrt((err**2).mean()),int((g[name]*g.truth>0).sum())


if __name__=='__main__':
    rows = run(raw)
    path = root / '03-signals' / 'bayes-tests.csv'
    if '--write' in sys.argv:
        rows.to_csv(path,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(rows,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    test = rows[rows.train_n>0]
    main = test.query('sessions==63 and lag==0')
    print('Rule, absolute price error, relative error, root mean squared error, correct signs')
    for k in ['drift','direct','half','manifold','price_fit','quarter','three_quarters',*specs]:
        print(k,*[round(float(x),8) for x in metrics(main,k)])
    print(main.groupby('entry')[['train_n','price_factor','bayes_factor','posterior_mean','q05','q95']].first().to_string())
    for key,g in test.groupby(['lag','sessions']):
        print(key,*[round(float(metrics(g,k)[0]),8) for k in ['half','price_fit','bayes']])
