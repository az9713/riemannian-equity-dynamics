"""Optional raw-data rebuild: python scripts/shared-final/final_inputs.py DIRECTORY."""

import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.special import digamma, polygamma
from scipy.stats import norm, t

root = Path(__file__).resolve().parents[2] / 'data'
groups = dict(
    mag="AAPL AMZN GOOGL META MSFT NVDA TSLA",
    sectors="XLB XLE XLF XLI XLK XLP XLU",
    countries="EWG EWJ EWA EWU EWC EWZ EWH",
    mixed="SPY TLT GLD DBC EEM IWM LQD",
)
tri = np.triu_indices(7)
fields = [f"c{i + 1}{j + 1}" for i, j in zip(*tri)]


def fund(folder, symbol):
    r = json.loads((folder / f"finalraw_{symbol}.txt").read_bytes())["chart"]["result"][
        0
    ]
    assert r["meta"]["symbol"] == symbol
    ix = pd.to_datetime(r["timestamp"], unit="s").strftime("%Y-%m-%d")
    return pd.Series(r["indicators"]["adjclose"][0]["adjclose"], index=ix)


def persistence(points):
    # Vietoris-Rips H0 and H1 over the field of two elements.
    n = len(points)
    dist = squareform(pdist(points))
    edges = sorted(combinations(range(n), 2), key=lambda e: (dist[e], e))
    rank = {e: i for i, e in enumerate(edges)}
    components = list(range(n))
    deaths, cycles = [], set()
    for i, (a, b) in enumerate(edges):
        x, y = components[a], components[b]
        if x == y:
            cycles.add(i)
        else:
            deaths.append(dist[a, b])
            components = [x if z == y else z for z in components]
    faces = [
        tuple(rank[e] for e in combinations(face, 2))
        for face in combinations(range(n), 3)
    ]
    pivots = {}
    bars = []
    for face in sorted(faces, key=max):
        col = sum(1 << i for i in face)
        while col:
            pivot = col.bit_length() - 1
            if pivot in pivots:
                col ^= pivots[pivot]
            else:
                pivots[pivot] = col
                bars.append(dist[edges[max(face)]] - dist[edges[pivot]])
                break
    assert len(deaths) == n - 1 and set(pivots) == cycles and min(bars) >= 0
    return dict(
        tree=sum(deaths),
        last=max(deaths),
        loops=sum(bars),
        longest=max(bars),
        spread=dist[np.triu_indices(n, 1)].mean(),
    )


def fisher(window, nu):
    # Student law parameterized by covariance rather than scale.
    p = window.shape[1]
    cov = np.cov(window.T)
    q = np.sum(window * np.linalg.solve(cov, window.T).T, axis=1)
    k = nu - 2
    a, b = p / 2, nu / 2
    # U=q/(q+k) follows Beta(a,b) under the fitted family.
    # Score is constant + log(1-U)/2 + (nu+p)*U/(2*k).
    c = (nu + p) / (2 * k)
    score = 0.5 * (digamma(a + b) - digamma(b) - p / k - np.log1p(q / k)) + c * q / (
        q + k
    )
    info = (
        0.25 * (polygamma(1, b) - polygamma(1, a + b))
        + c * c * a * b / ((a + b) ** 2 * (a + b + 1))
        - c * a / (a + b) ** 2
    )
    assert info > 0
    return np.clip(nu + 0.25 * score.mean() / info, 3.0, 60.0)


def build(folder):
    panels = {}
    for group, syms in groups.items():
        df = pd.concat(
            [
                pd.read_csv(folder / (s + ".csv"), index_col="date")[s]
                if group == "mag"
                else fund(folder, s)
                for s in syms.split()
            ],
            axis=1,
        ).sort_index()
        df = df.loc["2012-05-18":"2026-12-31"]
        assert df.index.is_unique and (df > 0).all().all()
        panels[group] = np.log(df).diff().iloc[1:]
        assert panels[group].index.equals(panels["mag"].index)
    opts = {}
    for sym in ["VIX", "VIX3M", "VIX9D", "VVIX"]:
        raw = pd.read_csv(folder / f"finalraw_{sym}.txt")
        opts[sym] = pd.Series(
            raw.iloc[:, -1].values,
            index=pd.to_datetime(raw.DATE).dt.strftime("%Y-%m-%d"),
        )
    opt = pd.DataFrame(opts).sort_index().dropna()
    credit = np.log(fund(folder, "HYG") / fund(folder, "IEF")).diff(21)
    mats, info = [], []
    nu = 8.0
    for month, target in panels["mag"].loc["2013-01-01":].groupby(lambda x: x[:7]):
        start = target.index[0]
        for group, df in panels.items():
            past = df[df.index < start]
            end = past.index[-1]
            prior = past[past.index.str[:7] == end[:7]]
            for n, z in [("target", df.loc[target.index]), ("prior", prior)] + [
                (str(k), past.tail(k)) for k in [5, 21, 63, 126, 252, 756]
            ]:
                if n.isdigit() and len(z) < int(n):
                    continue
                mat = z.cov().values * 252
                if n == "5":
                    mat = 0.8 * mat + 0.2 * np.eye(7) * np.trace(mat) / 7
                assert np.linalg.eigvalsh(mat).min() > 0
                mats.append(
                    dict(
                        group=group,
                        month=month,
                        origin=end,
                        kind=n,
                        **dict(zip(fields, mat[tri])),
                    )
                )
        past = panels["mag"].loc[:end]
        optrow = opt.loc[:end].iloc[-1]
        assert (pd.Timestamp(end) - pd.Timestamp(optrow.name)).days <= 4
        cloud = []
        for j in range(31, -1, -1):
            z = past.values[len(past) - 21 - 2 * j : len(past) - 2 * j]
            cloud.append(np.corrcoef(z.T)[np.triu_indices(7, 1)])
        w = past.tail(126).values
        nu = fisher(w, nu)
        daily = w.mean(axis=1).std(ddof=1)
        thresh = -0.03 / daily

        def tail(v):
            return t.cdf(thresh * np.sqrt(v / (v - 2)), v)

        info.append(
            dict(
                month=month,
                origin=end,
                quote=optrow.name,
                implied=np.log(optrow.VIX / 100),
                slope=np.log(optrow.VIX3M / optrow.VIX),
                front=np.log(optrow.VIX9D / optrow.VIX),
                vvol=np.log(optrow.VVIX / 100),
                credit=credit.loc[end],
                nu=nu,
                sd=daily,
                normal=norm.cdf(thresh),
                student=tail(nu),
                fixed=tail(8.0),
                days=len(target),
                hits=int((target.mean(axis=1) < -0.03).sum()),
                **persistence(np.array(cloud)),
            )
        )
    for name, rows in [("matrices", mats), ("signals", info)]:
        d = pd.DataFrame(rows)
        assert not d.isna().any().any()
        d.to_csv(root / 'shared-final' / f"final-{name}.csv", index=False, lineterminator="\n")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
