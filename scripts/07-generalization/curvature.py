"""Closing experiment. Run python scripts/07-generalization/curvature.py to verify."""
import argparse
import numpy as np
import pandas as pd
from volatility import DATA, OUT, forecasts, spectral

W = 0.25
MONTHS = pd.period_range("2016-01", periods=132, freq="M").astype(str)
GROUPS = ["countries", "mixed", "sectors"]
PLAN = [("median", "cubic", "logarithmic")] + [
    ("median", "affine", model)
    for model in ("logarithmic", "arithmetic", "scalar_geometric", "recent")
] + [("mean", model, "logarithmic") for model in ("cubic", "affine")]


def matrices():
    df = pd.read_csv(DATA / "shared-final/final-matrices.csv")
    df = df.query("group != 'mag' and month >= '2016-01'")
    ix = pd.MultiIndex.from_product([MONTHS, GROUPS], names=["month", "group"])
    i, j = np.triu_indices(7)
    fields = [f"c{x+1}{y+1}" for x, y in zip(i, j)]
    result = {}
    for key in ("756", "63", "prior", "target"):
        z = df[df.kind == key].set_index(["month", "group"]).sort_index()
        assert z.index.equals(ix)
        assert (z.origin.str[:7].values == np.repeat((pd.PeriodIndex(MONTHS, freq="M")-1).astype(str), 3)).all()
        a = np.empty((len(ix), 7, 7))
        a[:, i, j] = a[:, j, i] = z[fields].values
        assert np.linalg.eigvalsh(a).min() > 0
        result[key] = a
    np.testing.assert_allclose(result["target"][:-3], result["prior"][3:])
    return result["756"], result["63"], result["target"]


def bracket(x, y):
    return x @ y - y @ x


def expansion(x, y):
    return (1-W)*x + W*y, W*(1-W)/12 * bracket(y-x, bracket(x, y))


def exact_log(x, y):
    h, inv = spectral(x/2, np.exp), spectral(-x/2, np.exp)
    middle = inv @ spectral(y, np.exp) @ inv
    return spectral(h @ spectral(middle, lambda d: d**W) @ h, np.log)


def check_expansion(x, y):
    # A commuting control and a numerical check of the sign, coefficient and order.
    dx, dy = x*np.eye(7), y*np.eye(7)
    flat, shift = expansion(dx, dy)
    assert not shift.any()
    np.testing.assert_allclose(exact_log(dx, dy), flat, atol=1e-11)
    flat, shift = expansion(x, y)
    errors = []
    for scale in (0.2, 0.1, 0.05):
        difference = exact_log(scale*x, scale*y) - scale*flat
        errors.append(np.linalg.norm(difference/scale**3-shift)/np.linalg.norm(shift))
    assert errors[-1] < 0.01 and np.allclose(np.divide(errors[:-1], errors[1:]), 4, rtol=0.1)
    print("Relative cubic coefficient errors", errors)


def calibrate(f, truth, mode):
    # Axis zero is calendar month. Do not include the forecast month's residual.
    if mode == "raw":
        return f[12:]
    reducer = {"mean": np.mean, "median": np.median}[mode]
    residual = truth-f
    shift = np.stack([reducer(residual[t-12:t], axis=0) for t in range(12, len(f))])
    return np.maximum(f[12:]+shift, 0)


def holm(p):
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return out


def inference(loss):
    rows, gaps = [], []
    for mode, candidate, control in PLAN:
        a, b = (loss[mode+"_"+k] for k in (candidate, control))
        d = b-a
        gaps.append(d)
        raw = loss["raw_"+control]-loss["raw_"+candidate]
        rows.append(dict(mode=mode, candidate=candidate, control=control, raw_gain=raw.mean(),
                         candidate_loss=a.mean(), control_loss=b.mean(), gain=d.mean(),
                         percent=100*d.mean()/b.mean(), wins=int((d>0).sum()),
                         first=d[:60].mean(), second=d[60:].mean()))
    table = pd.DataFrame(rows)
    x = np.column_stack(gaps)
    observed = x.mean(axis=0)
    for length in (3, 6, 12):
        rng = np.random.default_rng(9713)
        blocks = sum(np.roll(x-observed, -j, axis=0) for j in range(length))
        samples = np.vstack([blocks[rng.integers(120, size=(1000, 120//length))].sum(axis=1)/120
                             for _ in range(100)])
        p = (1+(np.abs(samples) >= np.abs(observed)-1e-14).sum(axis=0))/100001
        table[f"p{length}"] = p
        table[f"holm{length}"] = holm(p)
        if length == 6:
            table["lower"], table["upper"] = observed-np.quantile(samples, [0.975, 0.025], axis=0)
    return table


def run():
    a, b, target = matrices()
    x, y = spectral(a, np.log), spectral(b, np.log)
    check_expansion(x, y)
    flat, shift = expansion(x, y)
    f = forecasts(a, b)
    def vol(m):
        return 100*np.sqrt(m.diagonal(axis1=1, axis2=2))
    f["cubic"] = vol(spectral(flat+shift, np.exp))
    np.testing.assert_allclose(vol(spectral(exact_log(x, y), np.exp)), f["affine"], atol=1e-9)
    truth = vol(target).reshape(132, 3, 7)
    losses = {}
    for mode in ("raw", "median", "mean"):
        for name in ("logarithmic", "cubic", "affine", "scalar_geometric", "recent", "arithmetic"):
            pred = calibrate(f[name].reshape(truth.shape), truth, mode)
            losses[mode+"_"+name] = abs(pred-truth[12:]).mean(axis=(1, 2))
    prior = pd.read_csv(OUT / "volatility-baskets.csv").groupby("month").mean(numeric_only=True)
    assert prior.index.tolist() == MONTHS[12:].tolist()
    for name in ("logarithmic", "affine", "scalar_geometric", "recent", "arithmetic"):
        np.testing.assert_allclose(losses["raw_"+name], prior[name], atol=1e-9)
    return {"curvature-monthly": pd.DataFrame(dict(month=MONTHS[12:], **losses)),
            "curvature-tests": inference(losses)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, table in run().items():
        path = OUT / (name+".csv")
        if args.write:
            table.to_csv(path, index=False, lineterminator="\n")
        pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-9, rtol=1e-9)
    print(table.round(6).to_string(index=False))
