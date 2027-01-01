"""Optional input reconstruction: python scripts/02-returns/consensus_inputs.py snapshot.parquet DAILY_DIRECTORY
Use the pinned Yahoo Finance archive linked in methods.html and date,TICKER close files.
"""
import hashlib
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
src = Path(sys.argv[1])
assert hashlib.sha256(src.read_bytes()).hexdigest() == 'db618215903d1fca379cb681ab9a88a3b1e923d571a799c06acf8a193654e9dd'
tickers = 'AAPL AMZN GOOGL META MSFT NVDA TSLA'.split()
data = pd.read_parquet(src)
annual = data[(data.period_type=='annual') & (data.currency=='USD') &
              (data.report_date>'2026-02-13') & data.symbol.isin(tickers)]
annual = annual.sort_values('report_date').drop_duplicates('symbol').set_index('symbol')
prices = pd.concat([pd.read_csv(Path(sys.argv[2])/(t+'.csv'), index_col='date')[t]
                    for t in tickers+['SPY']],axis=1).sort_index()
pos = prices.index.get_loc('2026-02-13')
past = prices.iloc[pos-63:pos+1]
assert not past.isna().any().any() and past.index.is_unique
rows = []
for t in tickers:
    obs = annual.loc[t]
    cov = np.log(past[[t,'SPY']]).diff().dropna().cov().values*252
    row = dict(ticker=t, target=obs.report_date, analysts=int(obs.number_of_analysts),
               eps=float(obs.estimate_avg_eps), entry=past.index[-1], close=past[t].iloc[-1],
               stock=cov[0,0], cross=cov[0,1], market=cov[1,1])
    for days,key in [(7,'seven'),(30,'thirty'),(60,'sixty'),(90,'ninety')]:
        row['eps_'+str(days)] = float(obs[key+'_days_ago_estimate_avg_eps'])
    for h in (21,63,126,189):
        row['date_'+str(h)] = prices.index[pos+h]
        row['close_'+str(h)] = prices[t].iloc[pos+h]
    rows.append(row)
pd.DataFrame(rows).to_csv(root / '02-returns' / 'consensus-inputs.csv',index=False,lineterminator='\n')
