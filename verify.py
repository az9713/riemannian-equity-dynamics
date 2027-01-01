"""Run with Python 3.10+ from a checkout. Uses only the published files."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
from math import exp,expm1,isclose,log
from html.parser import HTMLParser
import csv,json,re

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
T=set("AAPL AMZN GOOGL META MSFT NVDA TSLA".split())
tables={f.name:f for f in DATA.glob('*/*.csv')}
assert len(tables)==len(list(DATA.rglob('*.csv')))==60, 'Missing, misplaced or duplicate table'
folders=json.loads((ROOT/'research-map.html').read_text(encoding='utf-8').split('const folders=')[1].split(';')[0])
assert len(set(folders))==7
for base in (DATA, ROOT/'scripts'):
    assert {d.name for d in base.iterdir() if d.is_dir() and not d.name.startswith('_')}==set(folders)|{'shared-final'}
routes=json.loads((ROOT/'404.html').read_text(encoding='utf-8').split('const routes = ')[1].split(';')[0])
# Only files published before the category move have legacy URLs.
assert len(routes)==75
for old,new in routes.items():
    target=ROOT/new
    assert target.is_file() and old==f'{target.parent.parent.name}/{target.name}',(old,new)
def rows(name):
    with tables[name].open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def near(x,y):
    assert isclose(float(x),float(y),rel_tol=1e-8,abs_tol=3e-7),(x,y)
# Independently reconcile the closing report with its monthly losses.
monthly=rows('curvature-monthly.csv')
tests=rows('curvature-tests.csv')
assert len(tests)==7 and [r['month'] for r in monthly]==[f'{y}-{m:02}' for y in range(2017,2027) for m in range(1,13)]
for test in tests:
    prefix=test['mode']+'_'
    gaps=[float(r[prefix+test['control']])-float(r[prefix+test['candidate']]) for r in monthly]
    near(mean(gaps),test['gain'])
    near(mean(gaps[:60]),test['first'])
    near(mean(gaps[60:]),test['second'])
    assert sum(g>0 for g in gaps)==int(test['wins'])
    assert all(float(test['holm'+b])>0.05 for b in ('3','6','12'))
class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids=set()
        self.links=[]
    def handle_starttag(self,tag,attributes):
        a=dict(attributes)
        if 'id' in a:self.ids.add(a['id'])
        if tag=='a':self.links.append(a['href'])
pages={}
for f in [*ROOT.glob('*.html'), *(ROOT/'companies').glob('*.html')]:
    if f.name=='404.html':continue
    d=Links()
    d.feed(f.read_text(encoding='utf-8'))
    pages[f.relative_to(ROOT).as_posix()]=d
# The catalog builds its study cards in the browser. Check the source data too.
catalog=(ROOT/'research-map.html').read_text(encoding='utf-8')
groups,_=json.JSONDecoder().raw_decode(catalog.split('const groups=',1)[1])
cards=[card for _,_,items in groups for card in items]
stages=[card[0] for card in cards]
assert [stages.count(s) for s in ('Completed','Closing','Context')]==[17,1,2]
assert sorted(s for s in stages if isinstance(s,int))==list(range(1,11))
assert len(cards)==30 and len(groups)==7
for stage,_,_,link in cards:
    if link and link!='index':
        page='final-report.html' if stage=='Closing' else 'methods.html'
        assert link in pages[page].ids,(page,link)
for name in ['README.md','index.html','research-map.html','final-report.html','methods.html']:
    text=(ROOT/name).read_text(encoding='utf-8')
    assert '28 experiments' in text and 'experiment 28' in text.lower(),name
    assert not re.search(r'\b27 (?:completed |original )?(?:experiments|studies)',text),name
for k,d in pages.items():
    for url in d.links:
        if url.startswith(('https://','http://')):continue
        f,_,anchor=url.partition('#')
        target=((ROOT/k).parent/f if f else ROOT/k).resolve()
        assert target.is_file(),(k,url)
        key=target.relative_to(ROOT).as_posix()
        if anchor:assert anchor in pages[key].ids,(k,url)
readme=(ROOT/'README.md').read_text(encoding='utf-8')
assert set(pages)==set(re.findall(r'https://az9713\.github\.io/riemannian-equity-dynamics/([\w/-]+\.html)',readme))
guides=[ROOT/'README.md', *(ROOT/'docs').glob('*.md'), *(ROOT/'scripts').glob('*/README.md')]
for doc in guides:
    for url in re.findall(r'\]\(([^)]+)\)',doc.read_text(encoding='utf-8')):
        if url.startswith(('https://','http://')):continue
        path,_,anchor=url.partition('#')
        target=(doc.parent/path).resolve()
        assert target.exists(),(doc,url)
        if anchor:assert anchor in pages[target.relative_to(ROOT).as_posix()].ids,(doc,url)
for doc in [*(ROOT/k for k in pages), *guides, *(ROOT/'scripts').glob('*/*.py')]:
    content=doc.read_text(encoding='utf-8')
    for command in re.findall(r'python ([\w/-]+\.py)\b',content):
        assert (ROOT/command).is_file(),(doc,command)
for f in tables.values():
    x=rows(f.name)
    if 'ticker' in x[0]:
        assert set(v['ticker'] for v in x)-{'Pooled'}==T,f
matches=defaultdict(list)
for m in rows('matches.csv'):
    assert m['known']<=m['origin']
    matches[m['ticker'],m['year']].append(m)
for group in matches.values():
    months=sorted(12*int(m['match'][:4])+int(m['match'][5:7]) for m in group)
    assert len(months)==3 and min(b-a for a,b in zip(months,months[1:]))>=12
def prediction(t,y):return median(float(v['logReturn']) for v in matches[t,y])
prices=rows('price-tests.csv')
hist={(v['ticker'],v['year']):v for v in rows('historical-tests.csv')}
assert len(prices)==35 and len(matches)==42
for x in prices:
    key=x['ticker'],x['year']
    near(prediction(*key),x['analog'])
    near(expm1(float(x['analog'])),hist[key]['estimate'])
    near(expm1(float(x['truth'])),hist[key]['actual'])
    near(.25*float(x['analog'])+.75*float(x['market']),x['regularized'])
for f in rows('forecasts.csv'):
    near(float(f['flatPrice'])*exp(prediction(f['ticker'],'2027')),f['originalAnalogPrice'])
risk=rows('risk-tests.csv')
for row in rows('results.csv'):
    t=row['ticker']
    q=[x for x in prices if t=='Pooled' or x['ticker']==t]
    assert len(q)==int(row['n'])
    flat=mean(abs(float(x['truth'])) for x in q)
    near(flat,row['flatMAE'])
    for k,dest in [('analog','analogMAE'),('market','marketMAE'),('regularized','blendMAE')]:
        near(mean(abs(float(x['truth'])-float(x[k])) for x in q),row[dest])
    near(1-float(row['analogMAE'])/flat,row['skill'])
    for method in ['Arithmetic','Geodesic']:
        errors=[float(x['error']) for x in risk if x['method']==method and (t=='Pooled' or x['ticker']==t)]
        assert len(errors)==len(q)
        near(mean(errors),row[method.lower()])
    near(1-float(row['geodesic'])/float(row['arithmetic']),row['riskSkill'])
scenarios={(x['ticker'],x['case']):x for x in rows('scenarios.csv')}
assert len(scenarios)==21
for x in scenarios.values():
    near(float(x['e1'])*float(x['m1']),x['target'])
    near((float(x['target'])+float(x['dividend']))/float(x['start'])-1,x['total'])
days=defaultdict(set)
for x in rows('paths.csv'):
    k=x['ticker'],x['case']
    s=scenarios[k]
    day=int(x['day'])
    days[k].add(day)
    u=day/365
    near(exp((1-u)*log(float(s['start']))+u*log(float(s['target']))),x['price'])
    near(float(x['eps'])*float(x['pe']),x['price'])
    assert float(x['varStock'])*float(x['varSPY'])>float(x['cov'])**2
    assert float(x['p10'])<=float(x['price'])<=float(x['p90'])
assert all(days[k]==set(range(366)) for k in scenarios)
print(f"Verified {len(pages)} pages, 35 stock-years, 42 match sets and 7,686 path observations.")

