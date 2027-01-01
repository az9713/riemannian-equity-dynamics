"""python scripts/05-regimes/transitions.py [--build DIRECTORY] [--write]. NumPy and pandas only."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import sys

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '04-risk'))
from risk_decade import root, names, fields, tri, power

basket = np.ones(7)/7
rules = dict(level=[],velocity=['speed','direction'],
             both=['speed','direction','accel','push'],
             flat=['flat_speed','flat_direction','flat_accel','flat_push'])
pairs = [('velocity','level'),('both','velocity'),('both','level'),('both','flat')]


def build(folder):
    prices = pd.concat([pd.read_csv(folder/(s+'.csv'),index_col='date')[s]
                        for s in names],axis=1).sort_index().loc['2012-05-18':'2026-12-31']
    assert prices.index.is_unique and (prices>0).all().all()
    r = np.log(prices).diff().iloc[1:]
    rows = []
    for month,g in r.loc['2012-10-01':].groupby(lambda t:t[:7]):
        recent = r.loc[:g.index[-1]].tail(63)
        assert len(recent)==63
        for kind,z in [('recent',recent),('realized',g)]:
            rows.append(dict(month=month,end=g.index[-1],kind=kind,
                             **dict(zip(fields,(252*z.cov().values)[tri]))))
    return pd.DataFrame(rows)


def logm(x):
    e,u = np.linalg.eigh(x)
    assert e.min()>0
    return (u*np.log(e))@u.T


def motion(c,b,a):
    # Current, preceding and twice-lagged covariance. Whiten at each endpoint.
    h,l = power(c,.5),power(c,-.5)
    bh,bl = power(b,.5),power(b,-.5)
    v = -logm(l@b@l)
    prev = -logm(bl@a@bl)
    transport = bh@power(bl@c@bl,.5)@bl
    q = l@transport@bh
    np.testing.assert_allclose(q@q.T,np.eye(7),atol=1e-10)
    acc = v-q@prev@q.T
    def project(x):
        return basket@x@basket/(basket@c@basket)
    dv,da = c-b,c-2*b+a
    return dict(speed=np.linalg.norm(v),direction=project(h@v@h),
                accel=np.linalg.norm(acc),push=project(h@acc@h),
                flat_speed=np.linalg.norm(dv)/np.linalg.norm(c),flat_direction=project(dv),
                flat_accel=np.linalg.norm(da)/np.linalg.norm(c),flat_push=project(da))


def features(inp):
    months = pd.period_range('2012-10','2026-12',freq='M').astype(str).tolist()
    assert len(inp)==2*len(months) and sorted(inp.month.unique())==months
    mats = {}
    for _,r in inp.iterrows():
        x = np.zeros((8,8))
        x[tri] = r[fields].to_numpy(float)
        x[tri[::-1]] = x[tri]
        assert np.linalg.eigvalsh(x).min()>0
        mats[r.month,r.kind] = x
    # Compare with all previously published monthly targets and 63-day inputs.
    prior = pd.read_csv(root / '04-risk' / 'risk-decade-inputs.csv')
    for _,r in prior[prior.kind.isin(['recent','target'])].iterrows():
        k = r.month if r.kind=='target' else r.origin[:7]
        key = 'realized' if r.kind=='target' else 'recent'
        np.testing.assert_allclose(mats[k,key][tri],r[fields].to_numpy(float),atol=1e-11)
    rows = []
    for i in range(2,len(months)-1):
        date = months[i]
        c,b,a = [mats[months[i-j],'recent'][:7,:7] for j in range(3)]
        row = dict(origin=date,month=months[i+1],**motion(c,b,a))
        for k,x in [('now',mats[date,'realized']),('recent',mats[date,'recent']),
                    ('next',mats[months[i+1],'realized'])]:
            row['basket_'+k] = np.sqrt(basket@x[:7,:7]@basket)
            row['market_'+k] = np.sqrt(x[7,7])
        rows.append(row)
    return pd.DataFrame(rows)


def predict(x,y):
    # Train on all rows except the last. y contains completed labels only.
    assert len(x)==len(y)+1
    train = x[:-1]
    sd = train.std(axis=0)
    z = (x-train.mean(axis=0))/np.where(sd>1e-12,sd,1)
    z = np.column_stack([np.ones(len(z)),z])
    t = z[:-1]
    penalty = np.diag([0.]+[4.]*(z.shape[1]-1))
    beta = np.zeros(z.shape[1])
    for _ in range(60):
        p = 1/(1+np.exp(-t@beta))
        grad = t.T@(p-y)+penalty@beta
        if np.max(np.abs(grad))<1e-9:
            break
        beta -= np.linalg.solve((t.T*(p*(1-p)))@t+penalty,grad)
    else:
        raise RuntimeError('Logistic fit did not converge')
    return 1/(1+np.exp(-z[-1]@beta))


def replay(d,target,threshold):
    current = d[target+'_now'].values
    recent = d[target+'_recent'].values
    high = (current>=threshold).astype(int)
    label = (d[target+'_next'].values>=threshold).astype(int)
    assert np.array_equal(label[:-1],high[1:])
    base = np.column_stack([high,np.log(current),np.log(recent)])
    matrices = {k:np.column_stack([base,d[cols].values]) for k,cols in rules.items()}
    out = []
    for j in range(48,len(d)):
        assert d.month[j-1]==d.origin[j] and d.month[j]>d.origin[j]
        row = dict(target=target,threshold=threshold,month=d.month[j],train_n=j,
                   current=high[j],future=label[j],event=int(high[j]!=label[j]))
        same = high[:j]==high[j]
        row['frequency'] = (1+np.sum(label[:j][same]!=high[j]))/(2+same.sum())
        for k,m in matrices.items():
            p = predict(m[:j+1],label[:j])
            row[k] = p if high[j]==0 else 1-p
        out.append(row)
    return pd.DataFrame(out)


def evaluate(ledger):
    rows = []
    gaps = []
    for (name,threshold),d in ledger.groupby(['target','threshold']):
        assert len(d)==120 and d.month.iloc[0]=='2017-01' and d.month.iloc[-1]=='2026-12'
        loss = d[['frequency',*rules]].sub(d.event,axis=0)**2
        for model,control in pairs:
            diff = loss[control]-loss[model]
            gaps.append(diff.values)
            rows.append(dict(target=name,threshold=threshold,model=model,control=control,
                             events=d.event.sum(),baseline=loss[control].mean(),
                             brier=loss[model].mean(),gain=diff.mean()))
    table = pd.DataFrame(rows)
    primary = ((table.target=='basket')&(table.threshold==.25)) | (
               (table.target=='market')&(table.threshold==.15))
    x = np.column_stack(gaps)
    obs = x.mean(axis=0)
    for b in (3,6,12):
        centered = x-obs
        sums = sum(np.roll(centered,-i,axis=0) for i in range(b))
        rng = np.random.default_rng(9713)
        e = np.vstack([sums[rng.integers(120,size=(1000,120//b))].sum(axis=1)/120
                       for _ in range(100)])
        p = (1+(e>=obs-1e-14).sum(axis=0))/100001
        table['p'+str(b)] = p
        if b==6:
            table['lower'],table['upper'] = obs-np.quantile(e,[.975,.025],axis=0)
            for mask in [primary,~primary]:
                ids = np.flatnonzero(mask)
                order = ids[np.argsort(p[ids])]
                table.loc[order,'holm'] = np.minimum(1,np.maximum.accumulate(
                    p[order]*np.arange(len(order),0,-1)))
    return table


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--build',type=Path)
    parser.add_argument('--write',action='store_true')
    args = parser.parse_args()
    source = root / '05-regimes' / 'transition-inputs.csv'
    if args.build:
        data = build(args.build)
        if args.write:
            data.to_csv(source,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(data,pd.read_csv(source))
    d = features(pd.read_csv(source))
    predictions = pd.concat([replay(d,t,s) for t,grid in [('basket',[.20,.25,.30]),
                            ('market',[.10,.15,.20])] for s in grid],ignore_index=True)
    tests = evaluate(predictions)
    for key,frame in [('features',d),('forecasts',predictions),('tests',tests)]:
        path = root / '05-regimes' / f'transition-{key}.csv'
        if args.write:
            frame.to_csv(path,index=False,lineterminator='\n')
        pd.testing.assert_frame_equal(frame,pd.read_csv(path),atol=1e-10,rtol=1e-10)
    print(tests.round(5).to_string(index=False))
