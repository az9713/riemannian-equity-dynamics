# Reading the data

The study uses split-adjusted daily closing prices from Yahoo Finance, excludes dividends when scoring price forecasts and uses SPY as the reference market. Company exhibits, filings and other sources are linked in the reports and indexed in [sources.csv](sources.csv). External pages can change. All logarithms are natural. Rates are decimals unless labeled otherwise.

## Historical tests

- [results.csv](results.csv) reports mean absolute errors (MAE) by stock and pooled. Skill is one minus model error divided by benchmark error. The benchmark is an unchanged price for price matching and arithmetic blending for covariance. Higher skill is better.
- [price-tests.csv](price-tests.csv) contains 35 annual stock observations. The truth column is realized log price return. The analog column is the median one-year log return after three historical matches. Market is the expanding median of completed calendar-year SPY log returns from 1994. Regularized weights analog at 25% and market at 75%. Trend adds scaled 63-session log returns to the matching distance. Own uses each stock’s historical median annual log return.
- [yearly-errors.csv](yearly-errors.csv) reports mean absolute log errors by outcome year. [historical-tests.csv](historical-tests.csv) covers all completed eligible periods in the saved sample, including earlier years. Estimate and actual use simple price returns. The error columns use absolute log differences.
- [matches.csv](matches.csv) records the three selected months per forecast, the outcome availability date, matrix distance and forward log return. December origins use 63 paired stock and SPY daily log returns. The closest candidates are accepted greedily with at least 12 months between starts. [optimal-matches.csv](optimal-matches.csv) instead minimizes the sum of distances over all feasible triples. It is a separate retrospective check.
- [risk-tests.csv](risk-tests.csv) contains four estimates for each of 35 stock-years. Error is affine-invariant distance to realized covariance over the last 63 sessions of the outcome year. Absolute volatility error uses annualized volatility in decimal units. The recent and long-run windows are 63 and 756 sessions. Both blends use 75% long-run weight.

## Forward scenarios

- [forecasts.csv](forecasts.csv) contains frozen one-year price estimates from historical rules. [scenarios.csv](scenarios.csv) gives discretionary endpoint assumptions for three scenarios per stock. E and M represent earnings per share and the price/earnings multiple at entry (0) and exit (1). Gain is simple price return. Total adds assumed dividends without reinvestment.
- [paths.csv](paths.csv) contains 366 calendar marks per scenario including day zero. Risk is annualized from daily log returns using 252 sessions. The index starts at 100. The p10 and p90 columns are pointwise stress percentiles from 20,000 circular block draws using the trailing 1,260 standardized returns, 21-session blocks and seed 20261231. Log offsets are centered at the simulated median. These are uncalibrated stresses. [stress-tests.csv](stress-tests.csv) compares three block lengths for the central valuation.
- [geometry.csv](geometry.csv) compares the implemented path with the constant-speed shortest path. [profiles.csv](profiles.csv) summarizes price history, drawdown and risk. The two clocks are derived in [the mathematical appendix](methods.html#s07).

The selected sample has survivorship bias. Rules were explored retrospectively. This release supports checking published arithmetic and matching outcomes. Recreating the full candidate search or simulation requires the underlying historical daily series, which are not redistributed.
