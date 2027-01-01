"""Run python scripts/03-signals/shrinkage.py to replay, or add --write to regenerate shrinkage-tests.csv."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
raw = pd.read_csv(root / '02-returns' / 'revision-tests.csv')
assert not raw.duplicated(['wave','ticker','lag','sessions']).any()
assert len(raw)==378 and (raw.entry < raw.end).all()
assert raw.groupby(['entry','sessions','lag']).size().eq(7).all()


def fit(x,y):
    """Return constrained absolute-loss minimizer interval and least-squares fit."""
    x,y = np.asarray(x),np.asarray(y)
    keep = x != 0
    if not keep.any():
        return 0.,1.,.5
    z,w = y[keep]/x[keep],np.abs(x[keep])
    ix = np.argsort(z)
    z,w = z[ix],w[ix]
    acc = w.cumsum()
    half = acc[-1]/2
    # Treat a tie within floating-point roundoff as an exact half split.
    tol = 1e-13*acc[-1]
    lo,hi = np.clip(z[np.searchsorted(acc,[half-tol,half+tol])],0,1)
    ls = np.clip((x@y)/(x@x),0,1)
    # Independent check: a piecewise linear loss attains a minimum at a kink or bound.
    candidates = np.r_[0.,1.,z[(z>=0)&(z<=1)]]
    best = np.abs(y-candidates[:,None]*x).sum(axis=1).min()
    for v in (lo,hi,(lo+hi)/2):
        assert np.isclose(np.abs(y-v*x).sum(),best,atol=1e-11,rtol=1e-12)
    return lo,hi,ls


def prepare(g):
    g = g.sort_values(['entry','ticker']).copy()
    g['x'] = g.direct-g.drift
    g['y'] = g.truth-g.drift
    g['relative'] = g.truth-g.groupby('entry').truth.transform('mean')
    np.testing.assert_allclose(g.half,g.drift+.5*g.x,atol=1e-12)
    return g


def replay(g):
    g = prepare(g)
    frames = []
    for date,z in g.groupby('entry'):
        past = g[g.end<date]
        row = z.copy()
        row['train_n'] = len(past)
        row['last_end'] = past.end.max() if len(past) else ''
        if len(past):
            assert past.end.max()<date and len(past)%7==0
        for label,target in [('price','y'),('peer','relative')]:
            lo,hi,ls = fit(past.x,past[target])
            row[label+'_lo'],row[label+'_hi'] = lo,hi
            row[label+'_factor'] = (lo+hi)/2
            row[label+'_ls'] = ls
            row[label+'_fit'] = row.drift+row[label+'_factor']*row.x
        row['squared_fit'] = row.drift+row.price_ls*row.x
        row['fit_dollars'] = row.close*np.exp(row.price_fit)
        x = row.x.to_numpy()
        m = (row.manifold-row.drift).to_numpy()
        beta = (x@m)/(x@x) if x@x else 0.
        row['projection'] = beta
        row['parallel'] = row.drift+beta*x
        assert abs(x@(m-beta*x))<1e-11
        frames.append(row)
    return pd.concat(frames,ignore_index=True)


def errors(g,name):
    return pd.DataFrame({'price':(g[name]-g.truth).abs(),
                         'peer':(g[name]-g.drift-g.relative).abs(),
                         'square':(g[name]-g.truth)**2})


def run():
    return pd.concat([replay(g) for _,g in raw.groupby(['lag','sessions'])],ignore_index=True)


if __name__=='__main__':
    assert fit([1,1],[.2,.8])[:2]==(.2,.8)
    assert fit([0,0],[1,2])[:2]==(0,1)
    panel = run()
    path = root / '03-signals' / 'shrinkage-tests.csv'
    if '--write' in sys.argv:
        panel.to_csv(path,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(panel,pd.read_csv(path,keep_default_na=False),
                                  atol=1e-11,rtol=1e-11)
    main = panel.query('lag==0 and sessions==63')
    print('Full-sample lower, upper, least squares')
    for label in ('y','relative'):
        print(label,fit(main.x,main[label]))
    for label,g in [('All',main),('After initialization',main[main.train_n>0])]:
        print(label,'price absolute error, peer absolute error, root mean squared error')
        for name in ('drift','direct','half','manifold','parallel','price_fit','peer_fit','squared_fit'):
            a,b,c = errors(g,name).mean()
            print(name, *[round(float(v),7) for v in (a,b,c**.5)])
    print(main.groupby('entry')[['train_n','price_factor','peer_factor','price_ls','projection']].first())
