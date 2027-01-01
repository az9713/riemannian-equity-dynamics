# Riemannian equity dynamics

**[Read the final research report](https://az9713.github.io/riemannian-equity-dynamics/final-report.html)** · All 28 experiments, including negative results, benchmark sensitivity, uncertainty and limitations.

### [Could we have anticipated the negative result?](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#retrospective)

The mathematics predicted a lower or equal volatility forecast for the affine blend relative to arithmetic averaging. It could not predict which would be more accurate. The strongest contribution was testing whether systematic overprediction could explain the apparent geometric advantage, then isolating the leading curvature term after calibration.

The retrospective covers [first principles](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#foreseeable), [what required data](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#measured), [why geometry could help](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#inductive), [a shorter research design](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#sequence) and the [revised scientific assessment](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#contribution).

### [Experiment 28 · Does curvature itself help?](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#curvature)

Adding the leading curvature term to a full log-Euclidean volatility forecast after trailing median calibration saved 0.00176 annualized percentage points (0.034%). It won 60 of 120 months. The two-sided block-bootstrap p-value was 0.658. None of seven contrasts survived Holm correction. This closes the project without establishing an investment advantage.

[Design](docs/curvature-protocol.md) · [Code](scripts/07-generalization/curvature.py) · [Monthly losses](data/07-generalization/curvature-monthly.csv) · [Tests](data/07-generalization/curvature-tests.csv)

A **[confounding mechanism](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#confounding)** is an alternative explanation mixed into the comparison. The affine rule lowers volatility forecasts relative to arithmetic averaging. When both tend to overpredict, lowering the forecast can improve accuracy even without useful information from curvature. After separate bias corrections, arithmetic edged ahead by 0.049 percentage point. That reversal was inconclusive.

The [interactive map](https://az9713.github.io/riemannian-equity-dynamics/research-map.html) covers 28 experiments. The 17 earlier studies, ten-experiment batch and closing study share observations. The ten batch proposals and experiment 28 use January 2017 through December 2026 and have separate multiple-testing corrections.

**[Ten-experiment batch and mathematical derivations](https://az9713.github.io/riemannian-equity-dynamics/methods.html#final-batch)** · [Results](data/shared-final/final-tests.csv) · [Reproduction guide](docs/FINAL-DATA.md)

Two gains survived adjustment across the ten batch tests. Before bias calibration, affine averaging reduced average absolute volatility error by 5.77% across three external fund baskets. An intrinsic covariance filter beat its log-coordinate counterpart, although a 63-day rolling estimate beat both. Neither result establishes higher investment returns. The fund baskets were selected retrospectively.

### [Credibility and benchmark sensitivity](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#credibility)

The exploratory follow-up to experiment 10 found a 1.54% average error reduction against a 63-day estimate, with wins in 48 of 120 months. The 95% interval for the saving crossed zero. No practical investment benefit is established. [Replay](scripts/07-generalization/volatility.py) · [Results](data/07-generalization/volatility-summary.csv) · [Monthly basket errors](data/07-generalization/volatility-baskets.csv)

## Original equity study

Does similarity in joint stock and market risk predict one-year equity returns? This study compares seven US equities over 2022–2026 and separates historical forecasts from conditional valuations for December 2027.

**[Read the results](https://az9713.github.io/riemannian-equity-dynamics/index.html)** · **[Interactive research map](https://az9713.github.io/riemannian-equity-dynamics/research-map.html)** · **[Mathematical derivations](https://az9713.github.io/riemannian-equity-dynamics/methods.html)**

Across 35 stock-years, covariance matching raised mean absolute log price error by **11.62%** versus an unchanged price (0.47630 vs 0.42673). Only Microsoft and Tesla beat that baseline individually. Geodesic blending reduced mean covariance distance by **1.76%** versus arithmetic blending (1.02597 vs 1.04436). Five shared years provide limited evidence.

## Company reports

| Company | Results and paths | Business analysis | Valuation |
|---|---|---|---|
| Apple | [AAPL](https://az9713.github.io/riemannian-equity-dynamics/companies/AAPL.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/AAPL-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/AAPL-valuation.html) |
| Amazon | [AMZN](https://az9713.github.io/riemannian-equity-dynamics/companies/AMZN.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/AMZN-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/AMZN-valuation.html) |
| Alphabet | [GOOGL](https://az9713.github.io/riemannian-equity-dynamics/companies/GOOGL.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/GOOGL-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/GOOGL-valuation.html) |
| Meta Platforms | [META](https://az9713.github.io/riemannian-equity-dynamics/companies/META.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/META-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/META-valuation.html) |
| Microsoft | [MSFT](https://az9713.github.io/riemannian-equity-dynamics/companies/MSFT.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/MSFT-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/MSFT-valuation.html) |
| NVIDIA | [NVDA](https://az9713.github.io/riemannian-equity-dynamics/companies/NVDA.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/NVDA-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/NVDA-valuation.html) |
| Tesla | [TSLA](https://az9713.github.io/riemannian-equity-dynamics/companies/TSLA.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/companies/TSLA-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/companies/TSLA-valuation.html) |

## Repository guide

The four overview pages stay at the top level. Run the commands below from the repository root and keep the directory layout intact.

| Directory | Contents |
| --- | --- |
| [companies/](companies/) | Results, business research and valuation for each of the seven companies |
| [data/](data/) | Published inputs, forecasts, monthly ledgers and statistical tests, organized by research question |
| [scripts/](scripts/) | Python analyses, optional input builders and independent numerical checks |
| [docs/](docs/) | [Original data dictionary](docs/DATA.md), [final protocol](docs/final-protocol.md) and [replay guide](docs/FINAL-DATA.md) |

### Find an experiment

Directory numbers follow the [interactive research map](https://az9713.github.io/riemannian-equity-dynamics/research-map.html). The ten batch studies share one runner and ledger because the significance correction spans all ten tests. Each category guide links to its part of the analysis.

| Map category | Data | Scripts and guide | Batch proposals and closing study |
| --- | --- | --- | --- |
| I · Representation and geometry | [Data](data/01-geometry/) | [Guide](scripts/01-geometry/) | 8 |
| II · Return prediction | [Data](data/02-returns/) | [Guide](scripts/02-returns/) | — |
| III · Signal extraction and statistical estimation | [Data](data/03-signals/) | [Guide](scripts/03-signals/) | 4 |
| IV · Risk and probability distributions | [Data](data/04-risk/) | [Guide](scripts/04-risk/) | 2, 5, 7 |
| V · Market regime transitions | [Data](data/05-regimes/) | [Guide](scripts/05-regimes/) | 1, 3, 6 |
| VI · Portfolio optimization and economic value | [Data](data/06-portfolios/) | [Guide](scripts/06-portfolios/) | — |
| VII · Machine learning and generalization | [Data](data/07-generalization/) | [Guide](scripts/07-generalization/) | 9, 10 and [experiment 28](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#curvature) |
| Shared ten-experiment batch | [Data](data/shared-final/) | [Guide](scripts/shared-final/) | 1–10 |

## Data and checks

[Scoreboard](data/02-returns/results.csv) · [Data dictionary](docs/DATA.md) · [Sources](data/02-returns/sources.csv) · [Verification script](verify.py)

Run `python verify.py` from this directory with Python 3.10 or later. The checks use the standard library. The 2027 scenarios reflect assumptions as of 31 December 2026. Historical matching results do not validate those scenarios. All results are research estimates, with no investment recommendation implied.
