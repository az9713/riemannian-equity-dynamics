"""Replay and check the seven-stock consensus test with Python, pandas and NumPy."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
data = pd.read_csv(root / '02-returns' / 'consensus-inputs.csv')
assert data.ticker.tolist() == 'AAPL AMZN GOOGL META MSFT NVDA TSLA'.split()
assert (data.entry=='2026-02-13').all() and (data.target>data.entry).all()
market = pd.read_csv(root / '02-returns' / 'market-annual.csv',index_col='year').log_return.loc[1994:2025]
assert len(market)==32
a,b,c = (data[k].to_numpy() for k in ('stock','cross','market'))
C = np.stack([a,b,b,c],axis=1).reshape(-1,2,2)
e,U = np.linalg.eigh(C)
assert e.min()>0
L = (U*e[:,None,:]**(-.5))@U.transpose(0,2,1)
eig = np.linalg.eigvalsh(L[:,None]@C[None,:]@L[:,None])
affine = (np.log(eig)**2).sum(axis=2)
flat = ((C[:,None]-C[None,:])**2).sum(axis=(2,3))
np.fill_diagonal(affine,0)
np.testing.assert_allclose(affine,affine.T,atol=1e-10)


def norm(d):
    return d/d[np.triu_indices(len(d),1)].mean()


def scalar(x):
    return norm((x[:,None]-x[None,:])**2)


def center(x):
    return x-x.mean()


def smooth(d,x):
    K = np.exp(-.5*d)
    return center(K@x/K.sum(axis=1))


def signals(days):
    P = data.close.to_numpy()
    E = data.eps.to_numpy()
    old = data['eps_'+str(days)].to_numpy()
    assert min(P.min(),E.min(),old.min())>0
    change = np.log(E/old)
    vr = scalar(E/P)+scalar((E-old)/P)
    return {'market':np.zeros(7), 'direct':center(change),
            'fundamental':smooth(vr,change), 'flat':smooth(vr+norm(flat),change),
            'manifold':smooth(vr+norm(affine),change)}


frames = []
for days in [90,60,30,7]:
    offsets = signals(days)
    for h in [21,63,126,189]:
        end = data['date_'+str(h)]
        assert (end>data.entry).all() and end.nunique()==1
        base = market.median()*h/252
        frame = pd.DataFrame(dict(ticker=data.ticker,days=days,sessions=h,end=end))
        for name,x in offsets.items():
            frame[name] = base+x
            assert abs(x.mean())<1e-12
        frame['price'] = data.close*np.exp(frame.manifold)
        frame['truth'] = np.log(data['close_'+str(h)]/data.close)
        frames.append(frame)
scores = pd.concat(frames,ignore_index=True)


def report(g,model):
    pred,truth = g[model],g.truth
    return [float((pred-truth).abs().mean()),float((center(pred)-center(truth)).abs().mean()),
            int((pred*truth>0).sum()),float(pred.rank().corr(truth.rank())) if model!='market' else None]


if __name__=='__main__':
    path = root / '02-returns' / 'consensus-tests.csv'
    if '--write' in sys.argv:
        scores.to_csv(path,index=False,lineterminator='\n')
    else:
        pd.testing.assert_frame_equal(scores,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    main = scores.query('days==90 and sessions==63')
    print(main.to_string(index=False))
    for key in ['market','direct','fundamental','flat','manifold']:
        print(key,report(main,key))
    for pair,g in scores.groupby(['days','sessions']):
        if pair[0]==90 or pair[1]==63:
            print(pair,report(g,'market')[:2],report(g,'manifold'))
