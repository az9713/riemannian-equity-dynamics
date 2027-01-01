"""Run python scripts/03-signals/quarter.py to verify, or add --write to refresh quarter-tests.csv."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02-returns'))
import revisions
from bayes import decision, metrics

root = Path(__file__).resolve().parents[2] / 'data'
early = pd.read_csv(root / '03-signals' / 'earlier-revisions.csv')
assert len(early) == 28 and early.url.is_unique and (early.revision_pct > -100).all()
if '--build' in sys.argv:
    # Optional cross-check using local daily files as described in revisions.py.
    original = revisions.sources
    try:
        revisions.sources = early
        rebuilt = revisions.build(Path(sys.argv[sys.argv.index('--build')+1]))
        pd.testing.assert_frame_equal(rebuilt, pd.read_csv(root / '03-signals' / 'earlier-inputs.csv'))
    finally:
        revisions.sources = original


def run():
    data = pd.concat([pd.read_csv(root / folder / filename) for folder, filename in [
        ('03-signals', 'earlier-inputs.csv'), ('02-returns', 'revision-inputs.csv')
    ]])
    panel = data.merge(pd.concat([early,revisions.sources]),on=['wave','ticker'],
                       validate='many_to_one',how='left')
    assert len(panel)==182 and (panel.published<panel.entry).all()
    frames = []
    for (lag,date),z in panel.groupby(['lag','entry']):
        assert sorted(z.ticker)==revisions.tickers and z.wave.nunique()==1
        r = np.log1p(z.revision_pct/100)
        for h in (21,42,63):
            g = z[['wave','ticker','entry','lag','close','published']].copy()
            g['sessions'] = h
            g['end'] = z[f'end_{h}']
            assert g.end.nunique()==1 and (g.end>date).all()
            g['truth'] = np.log(z[f'close_{h}']/g.close)
            g['drift'] = revisions.market.loc[1994:int(date[:4])-1].median()*h/252
            g['x'] = r-r.mean()
            g['y'] = g.truth-g.drift
            assert abs(g.x.sum())<1e-12
            frames.append(g)
    out = []
    for (_,h),pool in pd.concat(frames).groupby(['lag','sessions']):
        for date,z in pool.groupby('entry'):
            past = pool.loc[pool.end<date,['x','y']]
            z = z.copy()
            z['train_n'] = len(past)
            for name,prior in [('bayes',2),('cautious',(1,3))]:
                weight = decision(past,z.x.to_numpy(),h,prior)[0]
                z[name+'_factor'] = weight
                z[name] = z.drift+weight*z.x
            for name,w in [('quarter',.25),('half',.5),('direct',1)]:
                z[name] = z.drift+w*z.x
            z['gap'] = (z.truth-z.bayes).abs()-(z.truth-z.quarter).abs()
            out.append(z)
    return pd.concat(out,ignore_index=True)


if __name__=='__main__':
    result = run()
    keys = ['lag','sessions','entry','ticker']
    assert len(result)==546 and not result.duplicated(keys).any()
    old = pd.read_csv(root / '03-signals' / 'bayes-tests.csv')
    cols = ['truth','drift','x','quarter','half','direct']
    pd.testing.assert_frame_equal(result.query("entry>='2024'").set_index(keys)[cols].sort_index(),
                                  old.set_index(keys)[cols].sort_index(),atol=1e-12,rtol=1e-12)
    path = root / '03-signals' / 'quarter-tests.csv'
    if '--write' in sys.argv:
        result.to_csv(path,index=False,lineterminator='\n')
    pd.testing.assert_frame_equal(result,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    for label,panel in [('original',old),('earlier',result.query("entry<'2024'")),('extended',result)]:
        main = panel.query('lag==0 and sessions==63 and train_n>0')
        print(label,len(main))
        for name in ['drift','quarter','cautious','half','bayes','direct']:
            print(name,*[round(float(v),8) for v in metrics(main,name)])
