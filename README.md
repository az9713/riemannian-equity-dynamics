# Riemannian equity dynamics

**[Read the final research report](https://az9713.github.io/riemannian-equity-dynamics/final-report.html)** · All 27 studies, including negative results, benchmark sensitivity, uncertainty and limitations.

The research map covers 27 studies of equity returns, risk, portfolio allocation and volatility regimes. The final ten experiments use monthly forecasts from January 2017 through December 2026.

**[Final ten experiments and mathematical derivations](https://az9713.github.io/riemannian-equity-dynamics/methods.html#final-batch)** · [Results](final-tests.csv) · [Reproduction guide](FINAL-DATA.md)

Two gains survived adjustment across ten tests. Affine averaging reduced average absolute volatility error by 5.77% across three external fund baskets. An intrinsic covariance filter beat its log-coordinate counterpart, although a 63-day rolling estimate beat both. Neither result establishes higher investment returns. The fund baskets were selected retrospectively.

## Original equity study

Does similarity in joint stock and market risk predict one-year equity returns? This study compares seven US equities over 2022–2026 and separates historical forecasts from conditional valuations for December 2027.

**[Read the results](https://az9713.github.io/riemannian-equity-dynamics/index.html)** · **[Interactive research map](https://az9713.github.io/riemannian-equity-dynamics/research-map.html)** · **[Mathematical derivations](https://az9713.github.io/riemannian-equity-dynamics/methods.html)**

Across 35 stock-years, covariance matching raised mean absolute log price error by **11.62%** versus an unchanged price (0.47630 vs 0.42673). Only Microsoft and Tesla beat that baseline individually. Geodesic blending reduced mean covariance distance by **1.76%** versus arithmetic blending (1.02597 vs 1.04436). Five shared years provide limited evidence.

## Company reports

| Company | Results and paths | Business analysis | Valuation |
|---|---|---|---|
| Apple | [AAPL](https://az9713.github.io/riemannian-equity-dynamics/AAPL.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/AAPL-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/AAPL-valuation.html) |
| Amazon | [AMZN](https://az9713.github.io/riemannian-equity-dynamics/AMZN.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/AMZN-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/AMZN-valuation.html) |
| Alphabet | [GOOGL](https://az9713.github.io/riemannian-equity-dynamics/GOOGL.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/GOOGL-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/GOOGL-valuation.html) |
| Meta Platforms | [META](https://az9713.github.io/riemannian-equity-dynamics/META.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/META-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/META-valuation.html) |
| Microsoft | [MSFT](https://az9713.github.io/riemannian-equity-dynamics/MSFT.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/MSFT-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/MSFT-valuation.html) |
| NVIDIA | [NVDA](https://az9713.github.io/riemannian-equity-dynamics/NVDA.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/NVDA-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/NVDA-valuation.html) |
| Tesla | [TSLA](https://az9713.github.io/riemannian-equity-dynamics/TSLA.html) | [Research](https://az9713.github.io/riemannian-equity-dynamics/TSLA-research.html) | [Assumptions](https://az9713.github.io/riemannian-equity-dynamics/TSLA-valuation.html) |

## Data and checks

[Scoreboard](results.csv) · [Data dictionary](DATA.md) · [Sources](sources.csv) · [Verification script](verify.py)

Run `python verify.py` from this directory with Python 3.10 or later. The checks use the standard library. The 2027 scenarios reflect assumptions as of 31 December 2026. Historical matching results do not validate those scenarios. All results are research estimates, with no investment recommendation implied.
