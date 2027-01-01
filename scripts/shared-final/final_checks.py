from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2] / 'data'


def read(k):
    return pd.read_csv(root / ("07-generalization" if k == "universes" else "shared-final") / f"final-{k}.csv")


d = read("ledger")
res = read("tests")
u = read("universes")
s = read("signals")
features = read("features")

from final_inputs import fields, persistence, tri
from scipy.integrate import quad
from scipy.linalg import eigh
from scipy.special import digamma, polygamma
from scipy.stats import beta

assert (
    abs(
        persistence(np.array([[0.0, 0], [0, 1], [1, 1], [1, 0]]))["longest"]
        - (np.sqrt(2) - 1)
    )
    < 1e-10
)
for nu in (3.0, 8.0, 20.0, 60.0):
    a, b = 3.5, nu / 2
    c = (nu + 7) / (2 * (nu - 2))
    f = (
        lambda u: 0.5 * (digamma(a + b) - digamma(b) - 7 / (nu - 2) + np.log(1 - u))
        + c * u
    )
    expect = quad(lambda u: beta.pdf(u, a, b) * f(u) ** 2, 0, 1, epsabs=1e-14)[0]
    info = (
        0.25 * (polygamma(1, b) - polygamma(1, a + b))
        + c * c * a * b / ((a + b) ** 2 * (a + b + 1))
        - c * a / (a + b) ** 2
    )
    assert abs(info - expect) < 1e-10
print("Topology and Fisher checks passed")
m = read("matrices")
for g, z in m.groupby("group"):
    for month, w in z[z.month >= "2017"].groupby("month"):

        def mat(k):
            x = np.zeros((7, 7))
            x[tri] = w[w.kind == k][fields].values[0]
            x[tri[::-1]] = x[tri]
            return x

        l, a, y = map(mat, ["756", "63", "target"])
        val, v = eigh(a, l)
        h = l @ v @ np.diag(val**0.25) @ v.T @ l
        rec = u[(u.month == month) & (u.universe == g) & (u.model == "affine")].iloc[0]
        assert (
            abs(
                100 * np.mean(abs(np.sqrt(h.diagonal()) - np.sqrt(y.diagonal())))
                - rec.vol
            )
            < 1e-9
        )
        ev = eigh(y, h, eigvals_only=True)
        assert abs(np.mean(ev - 1 - np.log(ev)) - rec.stein) < 1e-9
np.testing.assert_allclose(
    res.holm,
    [min(1, max(p * sum(res.p6 >= p) for p in res.p6 if p <= q)) for q in res.p6],
    atol=1e-12,
)
for n in [4, 10]:
    z = res.query("experiment==@n").iloc[0]
    m = d[d.experiment == n].pivot(index="month", columns="model", values="loss")
    delta = (m[z.control] - m[z.model]).values
    rng = np.random.default_rng(9713)
    i = (rng.integers(120, size=(100000, 20, 1)) + np.arange(6)) % 120
    sim = delta[i].mean(axis=(1, 2))
    assert abs(z.p6 - (1 + sum(sim >= 2 * delta.mean())) / 100001) < 1e-12
print("480 independent matrix checks, Holm and resampling verified")
# Verify the intrinsic filter using a generalized eigenproblem rather than whitening.
state = None
variance = 1.0
m = read("matrices")
for month, z in m[m.group == "mag"].groupby("month"):

    def get(kind):
        v = z.loc[z.kind == kind, fields].values[0]
        x = np.zeros((7, 7))
        x[tri] = v
        x[tri[::-1]] = v
        return x

    prior = get("prior")
    if state is None:
        state = prior
    else:
        variance = (variance + 0.1) / (variance + 1.1)
        vals, q = eigh(prior, state)
        state = state @ q @ np.diag(vals**variance) @ q.T @ state
        state = 0.5 * (state + state.T)
    if month >= "2017-01":
        e = eigh(get("target"), state, eigvals_only=True)
        loss = (e - 1 - np.log(e)).mean()
        actual = d.loc[
            (d.month == month) & (d.experiment == 4) & (d.model == "intrinsic"), "loss"
        ].item()
        assert abs(actual - loss) < 1e-8
assert len(d) == 5040 and len(res) == 10
print("Filter verified for all 120 months")
