"""Replay with python scripts/07-generalization/volatility.py. Use --write to refresh both tables."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data"
OUT = DATA / "07-generalization"


def spectral(matrix, function):
    values, vectors = np.linalg.eigh(matrix)
    return (vectors * function(values)[:, None, :]) @ vectors.transpose(0, 2, 1)


def forecasts(a, b):
    # A is the long window. B receives one quarter of the weight.
    def vol(matrix):
        return 100 * np.sqrt(matrix.diagonal(axis1=1, axis2=2))

    h = spectral(a, np.sqrt)
    inv = np.linalg.inv(h)
    affine = h @ spectral(inv @ b @ inv, lambda x: x**0.25) @ h
    arithmetic = 0.75 * a + 0.25 * b
    assert np.linalg.eigvalsh(arithmetic - affine).min() > -1e-10
    log_mean = spectral(0.75 * spectral(a, np.log) + 0.25 * spectral(b, np.log), np.exp)
    v, u = vol(a), vol(b)
    return dict(long=v, arithmetic=vol(arithmetic), volatility_mix=0.75*v + 0.25*u,
                scalar_geometric=v**0.75 * u**0.25, recent=u,
                logarithmic=vol(log_mean), affine=vol(affine))


def replay():
    raw = pd.read_csv(DATA / "shared-final/final-matrices.csv")
    raw = raw.query("group != 'mag' and month >= '2017-01'").set_index(["month", "group", "kind"])
    months = pd.period_range("2017-01", periods=120, freq="M").astype(str)
    index = pd.MultiIndex.from_product([months, ["countries", "mixed", "sectors"]],
                                       names=["month", "universe"])
    i, j = np.triu_indices(7)

    def matrices(kind):
        panel = raw.xs(kind, level="kind").sort_index()
        assert panel.index.tolist() == index.tolist()
        assert (panel.origin.str[:7] < panel.index.get_level_values(0)).all()
        m = np.empty((len(panel), 7, 7))
        m[:, i, j] = m[:, j, i] = panel[[f"c{x+1}{y+1}" for x, y in zip(i, j)]].values
        assert np.linalg.eigvalsh(m).min() > 0
        return m

    truth = 100 * np.sqrt(matrices("target").diagonal(axis1=1, axis2=2))
    errors = {name: f - truth for name, f in forecasts(matrices("756"), matrices("63")).items()}
    losses = pd.DataFrame({k: abs(e).mean(axis=1) for k, e in errors.items()}, index=index)
    prior = pd.read_csv(OUT / "final-universes.csv").query("universe != 'mag'")
    published = prior.pivot(index=["month", "universe"], columns="model", values="vol")
    for k in ["arithmetic", "affine", "logarithmic"]:
        np.testing.assert_allclose(losses[k], published.loc[index, k], atol=1e-9)

    # Keep the three baskets together. Resample 20 circular six-month blocks per draw.
    monthly = losses.groupby(level="month").mean()
    delta = monthly.sub(monthly.affine, axis=0)
    blocks = sum(np.roll(delta.values, -j, axis=0) for j in range(6))
    rng = np.random.default_rng(9713)
    draws = np.vstack([blocks[rng.integers(120, size=(1000, 20))].sum(axis=1)/120
                       for _ in range(100)])
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    summary = pd.DataFrame(dict(mae=monthly.mean(), signed_error=[e.mean() for e in errors.values()],
                                gain=delta.mean(), percent=100*delta.mean()/monthly.mean(),
                                affine_wins=(delta > 0).sum(), lower=lower, upper=upper))
    summary = summary.rename_axis("model")
    summary.loc["affine", ["gain", "percent", "affine_wins", "lower", "upper"]] = np.nan
    assert summary.loc["recent", "affine_wins"] == 48
    np.testing.assert_allclose(summary.loc["recent", ["lower", "upper"]], [-0.875138, 1.356222], atol=1e-6)
    return {"volatility-baskets": losses.reset_index(), "volatility-summary": summary.reset_index().rename_axis(None, axis=1)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, table in replay().items():
        path = OUT / (name + ".csv")
        if args.write:
            table.to_csv(path, index=False, lineterminator="\n")
        pd.testing.assert_frame_equal(table, pd.read_csv(path), atol=1e-9, rtol=1e-9)
    print(table.round(6).to_string(index=False))
