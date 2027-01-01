"""Run python scripts/shared-final/final_batch.py to verify, or add --write to regenerate results."""

import sys

import numpy as np
import pandas as pd
from final_inputs import fields, groups, root, tri
from pathlib import Path

# Resolve sibling research modules even when launched outside the checkout.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '04-risk'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '05-regimes'))
from risk_decade import geodesic, power, scores
from transitions import predict

data = pd.read_csv(root / 'shared-final' / "final-matrices.csv")
sig = pd.read_csv(root / 'shared-final' / "final-signals.csv")
dates = sig.month.tolist()
assert dates == pd.period_range("2013-01", "2026-12", freq="M").astype(str).tolist()
assert (sig.quote <= sig.origin).all() and (sig.origin.str[:7] < sig.month).all()
assert not data.duplicated(["group", "month", "kind"]).any()
assert data.origin.eq(data.month.map(sig.set_index("month").origin)).all()
panels = {g: [{} for _ in dates] for g in groups}
for (g, k), z in data.groupby(["group", "kind"]):
    for m, v in zip(z.month, z[fields].values):
        a = np.zeros((7, 7))
        a[tri] = v
        a[tri[::-1]] = v
        assert np.linalg.eigvalsh(a).min() > 0
        panels[g][dates.index(m)][k] = a
for series in panels.values():
    for i in range(1, len(series)):
        np.testing.assert_allclose(series[i]["prior"], series[i - 1]["target"])
mag = panels["mag"]
losses = []
details = []


def matrix_fn(x, fn):
    val, u = np.linalg.eigh(x)
    return (u * fn(val)[..., None, :]) @ np.swapaxes(u, -1, -2)


def log(x):
    return matrix_fn(x, np.log)


def exp(x):
    return matrix_fn(x, np.exp)


def record(number, i, model, score, estimate=None):
    losses.append(
        dict(
            experiment=number,
            month=dates[i],
            model=model,
            loss=float(score),
            estimate=estimate,
        )
    )


def blend(a, b):
    h, l = power(a, 0.5), power(a, -0.5)
    transport = l @ power(h @ b @ h, 0.5) @ l
    w = 0.75 * np.eye(7) + 0.25 * transport
    np.testing.assert_allclose(transport @ a @ transport, b, atol=1e-9)
    return dict(
        arithmetic=0.75 * a + 0.25 * b,
        affine=geodesic(a, b),
        logarithmic=exp(0.75 * log(a) + 0.25 * log(b)),
        bures=w @ a @ w,
    )


def bar(mats):
    mean = sum(mats) / len(mats)
    for _ in range(150):
        l, h = power(mean, -0.5), power(mean, 0.5)
        logs = log(l @ np.array(mats) @ l)
        direction = logs.mean(axis=0)
        if np.linalg.norm(direction) < 1e-8:
            return mean, np.mean(np.sum(logs**2, axis=(1, 2)))
        mean = h @ exp(0.5 * direction) @ h
    raise ArithmeticError("Barycenter did not converge")


def spectrum(c):
    d = np.sqrt(np.diag(c))
    eig, u = np.linalg.eigh(c / np.outer(d, d))
    p = eig / 7
    return p[-1], -p @ np.log(p), u[:, -2:]


def signals():
    previous = pd.read_csv(root / '05-regimes' / "transition-features.csv")
    assert dates == previous.month.tolist()
    out = []
    for i, z in enumerate(mag):
        r = z["63"]
        m = previous.iloc[i]
        np.testing.assert_allclose(
            np.sqrt([z["prior"].mean(), r.mean(), z["target"].mean()]),
            [m.basket_now, m.basket_recent, m.basket_next],
        )
        top, entropy, u = spectrum(r)
        prev = spectrum(mag[max(0, i - 1)]["63"])[2]
        rot = np.linalg.norm(
            np.arccos(np.clip(np.linalg.svd(u.T @ prev, compute_uv=False), 0, 1))
        )
        scales = [z[k] for k in ["5", "21", "63", "126", "252", "756"] if k in z]
        mid, dispersion = bar(scales)
        arith = np.mean(scales, axis=0)
        flat = np.mean(np.sum((scales - arith) ** 2, axis=(1, 2))) / np.sum(arith**2)
        out.append(
            dict(
                top=top,
                entropy=entropy,
                rotation=rot,
                dispersion=dispersion,
                flat_disp=flat,
                center=np.log(mid.mean()) / 2,
                scales=len(scales),
            )
        )
    d = pd.concat(
        [previous, sig.drop(columns=["month", "origin"]), pd.DataFrame(out)], axis=1
    )
    d["current"] = (d.basket_now >= 0.25).astype(int)
    d["now"] = np.log(d.basket_now)
    d["recent"] = np.log(d.basket_recent)
    y = (d.basket_next >= 0.25).to_numpy(dtype=int)
    assert np.array_equal(y[:-1], d.current.values[1:])
    base = ["current", "now", "recent"]
    option = ["implied", "front", "slope", "vvol", "credit"]
    intrinsic = ["speed", "direction", "accel", "push"]
    flat = ["flat_speed", "flat_direction", "flat_accel", "flat_push"]
    models = {
        1: dict(
            level=base,
            implied_only=option,
            combined=base + option,
            flat=base + option + flat,
            product=base + option + intrinsic,
        ),
        2: dict(
            level=base,
            linear=base + ["flat_disp"],
            multiscale=base + ["dispersion"],
            center=base + ["dispersion", "center"],
        ),
        3: dict(level=base, spectrum=base + ["top", "entropy", "rotation"]),
        6: dict(
            level=base,
            spread=base + ["spread"],
            topology=base + ["tree", "last", "loops", "longest"],
        ),
    }
    for i in range(48, len(d)):
        for number, variants in models.items():
            for name, columns in variants.items():
                # Begin at the second row so subspace rotation has a real lag.
                start = 1 if number == 3 else 0
                p = predict(d[columns].values[start : i + 1], y[start:i])
                record(number, i, name, (p - y[i]) ** 2, 1 - p if d.current[i] else p)
    return d[
        [
            "month",
            "current",
            "top",
            "entropy",
            "rotation",
            "dispersion",
            "flat_disp",
            "center",
            "scales",
        ]
    ]


def filtering():
    state = mag[0]["prior"]
    logs = log(state)
    variance = 1.0
    for i, z in enumerate(mag):
        if i:
            variance += 0.1
            gain = variance / (variance + 1)
            variance *= 1 - gain
            state = geodesic(state, z["prior"], gain)
            logs = (1 - gain) * logs + gain * log(z["prior"])
        if i >= 48:
            for name, f in [
                ("intrinsic", state),
                ("log_filter", exp(logs)),
                ("rolling", z["63"]),
            ]:
                record(4, i, name, scores(f, z["target"])[0], np.sqrt(f.mean()))


def tails():
    for i, z in sig.iloc[48:].iterrows():
        freq = z.hits / z.days
        for name in ["student", "normal", "fixed"]:
            p = z[name]
            record(5, i, name, freq * (1 - p) ** 2 + (1 - freq) * p**2, p)


def risk():
    for i in range(48, len(dates)):
        for g, series in panels.items():
            z = series[i]
            y = z["target"]
            for name, f in blend(z["756"], z["63"]).items():
                vol = 100 * np.abs(np.sqrt(np.diag(f)) - np.sqrt(np.diag(y))).mean()
                stein = scores(f, y)[0]
                details.append(
                    dict(month=dates[i], universe=g, model=name, vol=vol, stein=stein)
                )
                if g == "mag":
                    record(8, i, name, stein, vol)
    df = pd.DataFrame(details)
    for (m, k), z in df[df.universe != "mag"].groupby(["month", "model"]):
        assert len(z) == 3
        record(10, dates.index(m), k, z.vol.mean(), z.stein.mean())
    return df


def diffusion(count=512):
    rng = np.random.default_rng(9713)
    # Isotropic Gaussian innovations in an orthonormal symmetric basis.
    for i in range(48, len(mag)):
        z = mag[i]
        a, b, y = z["63"], z["756"], z["target"]
        actual = log(y).reshape(1, 49)
        normals = rng.standard_normal((count, 7, 7))
        noise = (normals + normals.transpose(0, 2, 1)) / 2

        def energy(name, values):
            x = values.reshape(count, 49)
            first = np.linalg.norm(x - actual, axis=1).mean()
            second = np.linalg.norm(x[: count // 2] - x[count // 2 :], axis=1).mean()
            record(7, i, name if count == 512 else name + "_2048", first - 0.5 * second)

        # Estimate scale on previously completed one-step innovations only.
        for name, w, scale in [
            ("intrinsic", 0.5, 1.0),
            ("log_ou", 0.5, 1.0),
            ("switch", 0.75 if z["prior"].mean() >= 0.25**2 else 0.25, 1.0),
        ]:

            def center(row):
                weight = (
                    w
                    if name != "switch"
                    else (0.75 if row["prior"].mean() >= 0.25**2 else 0.25)
                )
                if name == "log_ou":
                    return exp(weight * log(row["63"]) + (1 - weight) * log(row["756"]))
                return geodesic(row["756"], row["63"], weight)

            def residual(row):
                m = center(row)
                if name == "log_ou":
                    return np.linalg.norm(log(row["target"]) - log(m)) ** 2
                return scores(m, row["target"])[1] ** 2

            variance = np.mean([residual(row) for row in mag[:i] if "756" in row]) / 28
            mu = center(z)
            if name == "log_ou":
                values = log(mu) + np.sqrt(variance) * noise
            else:
                h = power(mu, 0.5)
                values = log(h @ exp(np.sqrt(variance) * noise) @ h)
            energy(name, values)
        # Conditional Wishart: 21 independent Gaussian return vectors.
        obs = rng.standard_normal((count, 21, 7)) @ power(geodesic(b, a, 0.5), 0.5)
        energy("wishart", log(obs.transpose(0, 2, 1) @ obs / 21))


def modes(row, intrinsic):
    ref = row["126"]
    l = power(ref, -0.5) if intrinsic else np.eye(7)
    _, u = np.linalg.eigh(l @ row["63"] @ l)
    v = l @ u
    diag = lambda k: np.diag(v.T @ row[k] @ v)
    base = diag("126")
    x = np.column_stack([np.log(diag(k) / base) for k in ["5", "21", "63", "prior"]])
    y = np.log(diag("target") / base)
    return x, y, np.linalg.inv(v).T, base


def neural():
    import torch
    from sklearn.ensemble import GradientBoostingRegressor

    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for intrinsic in [False, True]:
        rows = {
            g: [modes(row, intrinsic) for row in series] for g, series in panels.items()
        }
        for start in range(48, len(dates), 12):
            train = [item for batch in rows.values() for item in batch[:start]]
            x = np.vstack([z[0] for z in train])
            y = np.concatenate([z[1] for z in train])
            mean, std = x.mean(0), x.std(0)
            x = (x - mean) / std
            test = rows["mag"][start : start + 12]
            xt = (np.vstack([z[0] for z in test]) - mean) / std
            preds = []
            for seed in [17, 71, 113]:
                torch.manual_seed(seed)
                net = torch.nn.Sequential(
                    torch.nn.Linear(4, 16),
                    torch.nn.Tanh(),
                    torch.nn.Linear(16, 16),
                    torch.nn.Tanh(),
                    torch.nn.Linear(16, 1),
                ).double()
                opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0.001)
                for _ in range(100):
                    opt.zero_grad()
                    loss = (
                        (net(torch.from_numpy(x)).ravel() - torch.from_numpy(y))
                        .square()
                        .mean()
                    )
                    loss.backward()
                    opt.step()
                preds.append(net(torch.from_numpy(xt)).detach().numpy().ravel())
            label = "tangent_net" if intrinsic else "flat_net"
            predictions = {label: np.mean(preds, axis=0)}
            if intrinsic:
                predictions["ridge"] = y.mean() + xt @ np.linalg.solve(
                    x.T @ x + 4 * np.eye(4), x.T @ (y - y.mean())
                )
                predictions["trees"] = (
                    GradientBoostingRegressor(
                        n_estimators=50,
                        max_depth=2,
                        learning_rate=0.05,
                        random_state=17,
                    )
                    .fit(x, y)
                    .predict(xt)
                )

                # Sequence of four scales, not a sequence of future observations.
                class ScaleNet(torch.nn.Module):
                    def __init__(self, attention):
                        super().__init__()
                        self.attention = attention
                        if attention:
                            self.embed = torch.nn.Linear(1, 8)
                            self.pos = torch.nn.Parameter(0.1 * torch.randn(4, 8))
                            self.core = torch.nn.TransformerEncoderLayer(
                                8, 2, 16, dropout=0.0, batch_first=True
                            )
                        else:
                            self.core = torch.nn.GRU(1, 8, batch_first=True)
                        self.head = torch.nn.Linear(8, 1)

                    def forward(self, x):
                        z = x.unsqueeze(-1)
                        if self.attention:
                            z = self.core(self.embed(z) + self.pos)
                        else:
                            z = self.core(z)[0]
                        return self.head(z[:, -1]).ravel()

                for attention in [False, True]:
                    torch.manual_seed(17)
                    net = ScaleNet(attention).float()
                    opt = torch.optim.Adam(
                        net.parameters(), lr=0.01, weight_decay=0.001
                    )
                    index = [2, 1, 3, 0]
                    train = torch.tensor(x[:, index], dtype=torch.float32)
                    response = torch.tensor(y, dtype=torch.float32)
                    for _ in range(40):
                        opt.zero_grad()
                        loss = (net(train) - response).square().mean()
                        loss.backward()
                        opt.step()
                    value = net(torch.tensor(xt[:, index], dtype=torch.float32))
                    predictions["transformer" if attention else "recurrent"] = (
                        value.detach().numpy()
                    )
            for k, values in predictions.items():
                for j, (_, _, v, base) in enumerate(test):
                    f = (v * (base * np.exp(values[7 * j : 7 * j + 7]))) @ v.T
                    record(
                        9,
                        start + j,
                        k,
                        scores(f, mag[start + j]["target"])[0],
                        np.sqrt(f.mean()),
                    )


plan = {
    1: ("product", "flat"),
    2: ("multiscale", "level"),
    3: ("spectrum", "level"),
    4: ("intrinsic", "log_filter"),
    5: ("student", "normal"),
    6: ("topology", "level"),
    7: ("intrinsic", "log_ou"),
    8: ("bures", "affine"),
    9: ("tangent_net", "flat_net"),
    10: ("affine", "arithmetic"),
}


def test(d):
    rows, gaps = [], []
    for n, (model, control) in plan.items():
        z = d[d.experiment == n].pivot(index="month", columns="model", values="loss")
        assert z.index.tolist() == dates[48:] and np.isfinite(z.values).all()
        diff = z[control] - z[model]
        gaps.append(diff.values)
        rows.append(
            dict(
                experiment=n,
                model=model,
                control=control,
                candidate=z[model].mean(),
                baseline=z[control].mean(),
                gain=diff.mean(),
                wins=int((diff > 0).sum()),
                first_half=diff.iloc[:60].mean(),
                second_half=diff.iloc[60:].mean(),
            )
        )
    table = pd.DataFrame(rows)
    x = np.column_stack(gaps)
    obs = x.mean(axis=0)
    for b in [3, 6, 12]:
        rng = np.random.default_rng(9713)
        sums = sum(np.roll(x - obs, -j, axis=0) for j in range(b))
        err = np.vstack(
            [
                sums[rng.integers(120, size=(1000, 120 // b))].sum(axis=1) / 120
                for _ in range(100)
            ]
        )
        p = (1 + (err >= obs - 1e-14).sum(axis=0)) / 100001
        table["p" + str(b)] = p
        if b == 6:
            table["lower"], table["upper"] = obs - np.quantile(
                err, [0.975, 0.025], axis=0
            )
            order = np.argsort(p)
            table.loc[order, "holm"] = np.minimum(
                1, np.maximum.accumulate(p[order] * np.arange(10, 0, -1))
            )
    return table


if __name__ == "__main__":
    extra = signals()
    filtering()
    tails()
    comparisons = risk()
    diffusion()
    diffusion(2048)
    neural()
    ledger = (
        pd.DataFrame(losses)
        .sort_values(["experiment", "month", "model"])
        .reset_index(drop=True)
    )
    tests = test(ledger)
    for key, frame in [
        ("features", extra),
        ("universes", comparisons),
        ("ledger", ledger),
        ("tests", tests),
    ]:
        path = root / ("07-generalization" if key == "universes" else "shared-final") / f"final-{key}.csv"
        if "--write" in sys.argv:
            frame.to_csv(path, index=False, lineterminator="\n")
        pd.testing.assert_frame_equal(frame, pd.read_csv(path), atol=1e-7, rtol=1e-6)
    print(tests.round(6).to_string(index=False))
