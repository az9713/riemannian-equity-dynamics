"""python scripts/03-signals/decade.py [--build DAILY_DIR] [--write] or --analyst FILE.
Optional FILE is a separate, complete same-quarter consensus panel. See methods.html.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from bayes import decision
import sys

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '02-returns'))
from revisions import market, tickers

root = Path(__file__).resolve().parents[2] / 'data'
waves = pd.date_range('2016-01-01','2026-07-01',freq='QS').strftime('%Y-%m').tolist()


def build(directory):
    d = pd.read_csv(directory/'eps_history.csv').sort_values(['ticker','date'])
    d['wave'] = pd.to_datetime(d.date).dt.to_period('Q').dt.start_time.dt.strftime('%Y-%m')
    assert not d.duplicated(['wave','ticker']).any()
    d['seasonal'] = d.groupby('ticker').actual.diff(4).round(6)
    d['surprise'] = (d.actual-d.estimate).round(6)
    assert (pd.to_datetime(d.quarter).dt.year -
            pd.to_datetime(d.groupby('ticker').quarter.shift(4)).dt.year).dropna().eq(1).all()
    assert (d.quarter.str[5:7]==d.groupby('ticker').quarter.shift(4).str[5:7])[d.wave.isin(waves)].all()
    prices = pd.concat([pd.read_csv(directory/(t+'.csv'),index_col='date')[t]
                        for t in tickers],axis=1).sort_index()
    assert prices.index.is_unique
    parts = []
    for wave in waves:
        z = d[d.wave==wave].copy()
        assert z.ticker.tolist()==tickers
        j = prices.index.searchsorted(z.date.max(),side='right')
        z['entry'],z['end'] = prices.index[j],prices.index[j+63]
        z['close'],z['exit_close'] = prices.iloc[j].values,prices.iloc[j+63].values
        parts.append(z)
    return pd.concat(parts,ignore_index=True)[['wave','ticker','quarter','date','entry','end',
                                              'close','exit_close','seasonal','surprise']]


def forecast(d, signal):
    d = d.sort_values(['wave','ticker']).copy()
    assert d.wave.unique().tolist()==waves and len(d)==301
    assert (d.date<d.entry).all() and (d.entry<d.end).all()
    assert (d[['close','exit_close']]>0).all().all()
    assert d.groupby('wave').ticker.apply(list).apply(lambda x:x==tickers).all()
    assert d.groupby('wave')[['entry','end']].nunique().eq(1).all().all()
    assert d.entry.nunique()==43 and d.entry.is_monotonic_increasing
    if signal=='analyst':
        assert (pd.to_datetime(d.date)-pd.to_datetime(d.old_date)).dt.days.eq(30).all()
        assert d.quarter.eq(d.old_quarter).all() and d.quarter.notna().all()
        assert d[['prior','current']].gt(0).all().all()
        raw = np.log(d.current/d.prior)
    else:
        raw = d[signal]/d.close
    assert np.isfinite(raw).all()
    d['x'] = raw-raw.groupby(d.wave).transform('mean')
    d['drift'] = d.entry.map(lambda s:market.loc[1994:int(s[:4])-1].median()/4)
    d['truth'] = np.log(d.exit_close/d.close)
    d['y'] = d.truth-d.drift
    rows = []
    for entry,z in d.groupby('entry'):
        past = d.loc[d.end<entry,['x','y']]
        z = z.copy()
        z['train_n'] = len(past)
        z['weight'] = decision(past,z.x.to_numpy(),63,prior=2)[0]
        z['quarter'] = z.drift+.25*z.x
        z['bayes'] = z.drift+z.weight*z.x
        z['gap'] = (z.truth-z.bayes).abs()-(z.truth-z.quarter).abs()
        z['signal'] = signal
        rows.append(z)
    out = pd.concat(rows,ignore_index=True)
    out = out[out.wave>=waves[3]]
    assert len(out)==280 and out.train_n.min()>0
    return out[['signal','wave','ticker','entry','end','train_n','x','drift','truth',
                'quarter','weight','bayes','gap']]


def nonoverlap(d):
    accepted = []
    last = ''
    for entry,z in d.groupby('entry'):
        if entry>last:
            accepted.append(z)
            last = z.end.iloc[0]
    return pd.concat(accepted)


def infer(d, size, repeats=100000):
    assert d.groupby('entry').size().eq(7).all()
    paired = (d.truth-d.bayes).abs()-(d.truth-d.quarter).abs()
    np.testing.assert_allclose(paired,d.gap,atol=1e-12)
    x = d.groupby('entry').gap.mean().to_numpy()
    n = len(x)
    rng = np.random.default_rng(9713)
    start = rng.integers(n,size=(repeats,(n+size-1)//size))
    idx = ((start[:,:,None]+np.arange(size))%n).reshape(repeats,-1)[:,:n]
    errors = (x-x.mean())[idx].mean(axis=1)
    hi,lo = x.mean()-np.quantile(errors,[.025,.975])
    p = (1+np.count_nonzero(errors>=x.mean()-1e-14))/(repeats+1)
    return dict(rounds=n,block=size,fixed=(d.truth-d.quarter).abs().mean(),
                bayes=(d.truth-d.bayes).abs().mean(),gap=x.mean(),lower=lo,upper=hi,p=p)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--write',action='store_true')
    parser.add_argument('--analyst',type=Path)
    args = parser.parse_args()
    if args.analyst:
        test = forecast(pd.read_csv(args.analyst),'analyst')
        print(pd.DataFrame([infer(test,k) for k in (2,3,4)]).to_string(index=False))
        raise SystemExit
    source = root / '03-signals' / 'decade-inputs.csv'
    if args.build:
        data = build(args.build)
        if args.write:
            data.to_csv(source,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(data,pd.read_csv(source))
    panel = pd.read_csv(source)
    direct = pd.read_csv(root / '03-signals' / 'quarter-tests.csv').query('lag==0 and sessions==63 and train_n>0')
    assert len(direct)==84
    # Enumerate all ordered six-block draws for the direct two-date check.
    gaps = direct.groupby('entry').gap.mean().to_numpy()
    pairs = (gaps+np.roll(gaps,-1))/2
    totals = np.array([0.])
    for _ in range(6):
        totals = (totals[:,None]+pairs).ravel()
    assert totals.size==12**6
    tail = np.mean(totals/6-gaps.mean()>=gaps.mean()-1e-14)
    np.testing.assert_allclose(tail,0.2290792582947531)
    print('Enumerated bootstrap tail',tail)

    samples = {'revisions':direct, **{s:forecast(panel,s) for s in ['seasonal','surprise']}}
    results = pd.DataFrame([dict(signal=s,selection=label,**infer(z,k))
                            for s,d in samples.items()
                            for label,z,lengths in [('all',d,(2,3,4)),('nonoverlap',nonoverlap(d),(2,))]
                            for k in lengths])
    for name,frame in [('decade-tests',pd.concat([samples['seasonal'],samples['surprise']],ignore_index=True)),
                       ('decade-inference',results)]:
        path = root / '03-signals' / (name+'.csv')
        if args.write:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    print(results.to_string(index=False,float_format=lambda x:f'{x:.8f}'))
