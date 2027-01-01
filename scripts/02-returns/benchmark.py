"""python scripts/02-returns/benchmark.py [--build DAILY_DIRECTORY] [--write]"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import sys

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03-signals'))
from decade import infer, nonoverlap, tickers

root = Path(__file__).resolve().parents[2] / 'data'


def build(folder, dates):
    daily = pd.concat([pd.read_csv(folder/(t+'.csv'),index_col='date')[t]
                       for t in tickers+['SPY']],axis=1).sort_index()
    daily = daily.loc[daily.SPY.notna()]
    assert daily.index.is_unique
    rows = []
    for date in dates:
        j = daily.index.get_loc(date)
        assert j>=1260
        window = daily.iloc[j-1260:j+1]
        growth = np.log(window.iloc[-1]/window.iloc[0])/20
        assert growth.count()>=7 and window[growth.dropna().index].notna().all().all()
        rows.append(dict(entry=date,start=window.index[0],**growth.to_dict()))
    return pd.DataFrame(rows)


def replay(panel, history):
    assert len(history)==40 and history.entry.is_unique
    assert (history.start<history.entry).all()
    h = history.set_index('entry')
    base = panel.query("signal=='seasonal'").sort_values(['entry','ticker'])
    other = panel.query("signal=='surprise'").sort_values(['entry','ticker'])
    keys = ['entry','end','ticker','drift','truth']
    pd.testing.assert_frame_equal(base[keys].reset_index(drop=True),other[keys].reset_index(drop=True))
    d = base[keys].copy()
    assert len(d)==280 and d.groupby('entry').ticker.apply(list).apply(lambda v:v==tickers).all()
    d['pooled'] = d.entry.map(h[tickers].mean(axis=1))
    d['recent_market'] = d.entry.map(h.SPY)
    d['own'] = [h.loc[e,t] for e,t in zip(d.entry,d.ticker)]
    d['own'] = d.own.fillna(d.pooled)
    assert d.notna().all().all()
    for name,source in [('seasonal',base),('surprise',other)]:
        for rule in ['quarter','bayes']:
            d[name+'_'+rule] = source[rule].to_numpy()
    d['realized_group'] = d.groupby('entry').truth.transform('mean')
    d['residual'] = d.truth-d.drift
    return d.reset_index(drop=True)


def compare(d, candidate, baseline='drift', target='stock'):
    z = d[['entry','end']].copy()
    z['truth'],z['quarter'],z['bayes'] = d.truth,d[candidate],d[baseline]
    if target=='peer':
        for col in ['truth','quarter','bayes']:
            z[col] -= z.groupby('entry')[col].transform('mean')
    if target=='group':
        z['truth'] = d.realized_group
    z['gap'] = (z.truth-z.bayes).abs()-(z.truth-z.quarter).abs()
    # Exact absolute loss attribution, including crossing the realized value.
    u = z.quarter-z.bayes
    e = z.truth-z.bayes
    initial = u*np.where(e>=0,1.,-1.)
    penalty = 2*np.maximum(initial-e.abs(),0.)
    np.testing.assert_allclose(z.gap,initial-penalty,atol=1e-12)
    return z,initial.mean(),penalty.mean()


def market_tests(d):
    """Positive savings favor the market. Use matched draws for both tails."""
    rows = []
    for name in ['seasonal_quarter','seasonal_bayes','surprise_quarter','surprise_bayes','pooled']:
        forward,_,_ = compare(d,name)
        reverse,_,_ = compare(d,'drift',name)
        np.testing.assert_allclose(reverse.gap,-forward.gap,atol=1e-14)
        toward = (d[name]-d.drift)*np.where(d.residual>=0,1.,-1.)
        if name!='pooled':
            np.testing.assert_allclose(forward.gap,toward,atol=1e-12)
        up = infer(reverse,2)
        down = infer(forward,2)
        rows.append(dict(rule=name,market_mae=up['fixed'],
                         rule_mae=up['bayes'],market_saving=up['gap'],
                         lower=up['lower'],upper=up['upper'],p_market=up['p'],
                         p_rule=down['p'],p_two=min(1.,2*min(up['p'],down['p'])),
                         toward_count=int((toward>0).sum()),away_count=int((toward<0).sum()),
                         toward_total=toward.clip(lower=0).sum(),away_total=-toward.clip(upper=0).sum()))
    return pd.DataFrame(rows)


def summarize(d):
    rows = []
    def record(c,b='drift',target='stock',selection='all',k=2):
        sample = nonoverlap(d) if selection=='separate' else d
        z,alignment,overshoot = compare(sample,c,b,target)
        s = infer(z,k)
        rows.append(dict(candidate=c,baseline=b,target=target,selection=selection,
                         alignment=alignment,overshoot=overshoot,
                         wins=int((z.groupby('entry').gap.mean()>1e-12).sum()),
                         candidate_loss=s.pop('fixed'),baseline_loss=s.pop('bayes'),**s))
    record('pooled')
    for k in [3,4]:
        record('pooled',k=k)
    record('pooled',selection='separate')
    record('pooled',target='group')
    record('recent_market')
    record('pooled','recent_market')
    record('own','pooled')
    for c in ['own','seasonal_quarter','seasonal_bayes','surprise_quarter','surprise_bayes']:
        record(c)
        record(c,target='peer')
    return pd.DataFrame(rows)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    panel = pd.read_csv(root / '03-signals' / 'decade-tests.csv')
    source = root / '02-returns' / 'benchmark-inputs.csv'
    if args.build:
        hist = build(args.build,sorted(panel.entry.unique()))
        if args.write:
            hist.to_csv(source,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(hist,pd.read_csv(source))
    d = replay(panel,pd.read_csv(source))
    results = summarize(d)
    for name,frame in [('benchmark-tests',d),('benchmark-results',results),
                       ('market-tests',market_tests(d))]:
        path = root / '02-returns' / (name+'.csv')
        if args.write:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),rtol=1e-10,atol=1e-10)
    print(results[['candidate','baseline','target','wins','candidate_loss','gap','lower','upper','p']].to_string(index=False))
