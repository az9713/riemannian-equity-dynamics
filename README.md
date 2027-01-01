# Riemannian equity dynamics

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
