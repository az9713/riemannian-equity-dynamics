"""Python 3 with numpy and pandas. Run python scripts/02-returns/earnings.py from the repository root."""
from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
data = pd.read_csv(root / '02-returns' / 'earnings-inputs.csv').merge(
    pd.read_csv(root / '03-signals' / 'jacobi-tests.csv'),on=['ticker','year','origin'],validate='one_to_one')
data = data.sort_values(['year','ticker']).reset_index(drop=True)
assert data.groupby('year').size().to_dict() == dict.fromkeys(range(2017,2027),7)
assert (data.release < data.origin).all() and (data.close > 0).all()
assert (data.prior_release < data.release).all()
np.testing.assert_allclose(np.log(data.end_close / data.close),data.truth,atol=1e-8)
market = pd.read_csv(root / '02-returns' / 'market-annual.csv',index_col='year').log_return
truth = data.truth.to_numpy()
years = data.year.to_numpy()
relative = (data.truth-data.groupby('year').truth.transform('mean')).to_numpy()
a,b,c = (data['recent_'+k].to_numpy() for k in ('stock','cross','market'))
cov = np.stack([a,b,b,c],axis=1).reshape(-1,2,2)
e,u = np.linalg.eigh(cov)
assert e.min()>0
inv = (u*e[:,None,:]**(-.5))@u.transpose(0,2,1)
eigs = np.linalg.eigvalsh(inv[:,None]@cov[None,:]@inv[:,None])
dist = {'C': (np.log(eigs)**2).sum(axis=2)}
features = {'V': data.earnings/data.close,
            'R': (data.earnings-data.before)/data.close,
            'S': (data.earnings-data.consensus_based)/data.close}
for key, series in features.items():
    x = series.to_numpy()
    dist[key] = (x[:,None]-x[None,:])**2
models = ['C','CV','CR','CVR','VR','CVS','CVRS']
out = []
for y in range(2020,2027):
    train, test = years<y, years==y
    assert data.endpoint[train].max() <= data.origin[test].min()
    base = market.loc[1994:y-1].median()
    frame = data.loc[test,['year','ticker','origin','close','truth']].copy()
    frame['market'] = base
    frame['relative'] = relative[test]
    parts = {}
    for key, d in dist.items():
        # Compute scale on distinct unordered historical pairs only.
        sub = d[train][:,train]
        scale = sub[np.triu_indices(train.sum(),1)].mean()
        assert scale>0
        frame['scale_'+key] = scale
        parts[key] = d[test][:,train]/scale
    for model in models:
        squared = sum(parts[k] for k in model)
        weights = np.exp(-.5*squared)
        raw = (weights@relative[train])/weights.sum(axis=1)
        pred = base + raw - raw.mean()
        frame[model] = pred
        frame[model+'_price'] = data.close[test]*np.exp(pred)
        assert abs(pred.mean()-base)<1e-12
    out.append(frame)
scores = pd.concat(out,ignore_index=True)
path = root / '02-returns' / 'earnings-tests.csv'
if __name__ == '__main__':
    import sys
    if '--write' in sys.argv:
        scores.to_csv(path,index=False,lineterminator='\n')
    else:
        pd.testing.assert_frame_equal(scores,pd.read_csv(path),atol=1e-9,rtol=1e-9)
    for start,end in [(2022,2026),(2020,2021),(2020,2026)]:
        g = scores[scores.year.between(start,end)]
        print(start,end,'log error, relative error, correct signs, mean rank correlation')
        for key in ['market']+models:
            ranks = [z[key].rank().corr(z.truth.rank()) for _,z in g.groupby('year')] if key!='market' else [np.nan]
            err = (g[key]-g.truth).abs()
            centered = (g[key]-g.market-g.relative).abs()
            print(key, round(err.mean(),6),round(centered.mean(),6),
                  (g[key]*g.truth>0).sum(),round(np.mean(ranks),5))
