"""Optional rebuild from daily price files and a local quarterly earnings export.
Usage: python scripts/02-returns/earnings_inputs.py DIRECTORY
DIRECTORY contains TICKER.csv (date and split-adjusted close labeled by ticker)
and eps_history.csv (ticker,date,quarter,estimate,actual). Dates are ISO calendar
dates. Use announcement date for date, fiscal end for quarter and split-adjusted
diluted per-share amounts for both estimates and actuals. See methods.html.
"""
from pathlib import Path
import sys
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'
folder = Path(sys.argv[1])
reports = pd.read_csv(folder/'eps_history.csv').sort_values('date')
history = pd.read_csv(root / '03-signals' / 'jacobi-tests.csv')
rows = []
for ticker, group in history[history.year >= 2017].groupby('ticker'):
    prices = pd.read_csv(folder/(ticker+'.csv'), index_col='date')[ticker]
    for obs in group.itertuples():
        past = reports[(reports.ticker == ticker) & (reports.date < obs.origin)].tail(5)
        assert len(past) == 5
        assert pd.to_datetime(past.quarter).diff().dt.days.dropna().between(80,100).all()
        latest, previous = past.iloc[-1], past.iloc[0]
        middle = past.actual.iloc[1:4].sum()
        assert latest.date[:4] == obs.origin[:4]
        rows.append([ticker,obs.year,obs.origin,prices[obs.origin],prices[obs.endpoint],
                     latest.quarter,latest.date,previous.date,round(middle+previous.actual,4),
                     round(middle+latest.actual,4),round(middle+latest.estimate,4)])
columns = 'ticker year origin close end_close quarter release prior_release before earnings consensus_based'
frame = pd.DataFrame(rows,columns=columns.split())
assert len(frame)==70 and not frame.isna().any().any()
frame.to_csv(root / '02-returns' / 'earnings-inputs.csv',index=False,lineterminator='\n')
