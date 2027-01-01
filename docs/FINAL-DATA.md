# Final ten experiments

[Methods and evidence](https://az9713.github.io/riemannian-equity-dynamics/methods.html#final-batch) · [Primary comparisons](final-protocol.md) · [Results](../data/shared-final/final-tests.csv)

## Reproduction

Run `python scripts/shared-final/final_batch.py` and `python scripts/shared-final/final_checks.py` from the repository. No price download or model checkpoint is required. The tested environment used Python 3.13, NumPy 2.2.6, pandas 2.3.3, SciPy 1.16.0, scikit-learn 1.7.0 and PyTorch 2.11.0 on the central processor. The network implementation uses one thread and fixed seeds. Library and hardware changes may affect numerical reproducibility. Use `--write` on the batch program only when deliberately refreshing the published outputs.

## Inputs

- [Matrix windows](../data/shared-final/final-matrices.csv) hold annualized upper triangles for four seven-asset groups. Columns c11 through c77 use one-based positions in the symbol orders below. Origin is the last close before the forecast month. Kind is the trailing number of sessions, prior for the completed calendar month or target for the following realization. All use the sample covariance of daily natural log changes times 252. The five-day matrix is regularized as described in the methods. Missing long histories are omitted during initialization.
- [Additional signals](../data/shared-final/final-signals.csv) contain the last common Cboe quote date, scaled log index levels and term ratios, the high-yield relative return, Student degrees of freedom (nu), basket daily standard deviation (sd), normal and Student downside probabilities, and the persistence features. Tree and last are the sum and maximum component lifetimes. Loops and longest are the sum and maximum cycle lifetimes. Spread is mean pairwise distance. Days and hits are future counts for scoring only.
- [Motion](../data/05-regimes/transition-features.csv) comes from the previous public study. Columns ending in next are excluded from the regressors. The transition models predict the next high state and convert it to a change probability conditional on the current state.

## Outputs

- [Features](../data/shared-final/final-features.csv) contain current state, leading correlation share, spectral entropy, leading-plane rotation, affine dispersion, ordinary relative dispersion, log volatility of the geometric center and window count.
- [Ledger](../data/shared-final/final-ledger.csv) has one loss per model, experiment and forecast month. The estimate field is the transition probability for 1, 2, 3 and 6, forecast basket volatility in decimal units for 4 and 9, daily event probability for 5, empty for distributional draws in 7, volatility error in points for 8 and average Stein loss for 10. The primary loss for 8 is Stein and for 10 it is volatility error. The suffix 2048 denotes a simulation sensitivity run.
- [Universe panel](../data/07-generalization/final-universes.csv) contains two losses per blend, group and month. Vol is the average absolute annualized volatility error in percentage points. Stein is dimension-normalized covariance loss.
- [Tests](../data/shared-final/final-tests.csv) give the competing mean losses, control minus candidate gain, winning months, gains in each five-year half, raw one-sided probabilities at three block sizes, pointwise interval bounds and adjusted six-month probabilities.

## Optional reconstruction from source histories

The public replay uses derived matrices and signals. To reconstruct these separately in a working copy, run `python scripts/shared-final/final_inputs.py DIRECTORY` with local files as follows. This overwrites final-matrices.csv and final-signals.csv. Vendors may revise archived series.

1. Use the original split-adjusted [Yahoo Finance](https://finance.yahoo.com/) closing price files with date and ticker columns, named by symbol with a .csv extension, from 18 May 2012 through 31 December 2026. The stock order is AAPL AMZN GOOGL META MSFT NVDA TSLA.
2. Supply dividend-adjusted daily Yahoo Finance chart responses saved as finalraw_SYMBOL.txt. The [example query for XLB](https://query1.finance.yahoo.com/v8/finance/chart/XLB?period1=1262304000&period2=1798848000&interval=1d) shows the date parameters. Groups in order are sectors (XLB XLE XLF XLI XLK XLP XLU), countries (EWG EWJ EWA EWU EWC EWZ EWH), and mixed (SPY TLT GLD DBC EEM IWM LQD). HYG and IEF provide the credit proxy. The fixed fund baskets cover surviving instruments. They do not reconstruct historical index membership.
3. Save [VIX](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv), [VIX9D](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX9D_History.csv), [VIX3M](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX3M_History.csv) and [VVIX](https://cdn.cboe.com/api/global/us_indices/daily_prices/VVIX_History.csv) Cboe histories as finalraw_SYMBOL.txt. The rebuild reads the date and last field of each row. Historical index observations can include back-calculated values, so these retrospective features do not certify live availability at every origin.

## Exploratory follow-up

[Basket errors](../data/07-generalization/volatility-baskets.csv) gives mean absolute errors by month and universe. [Summary](../data/07-generalization/volatility-summary.csv) reports mean absolute error (mae), average forecast minus realized volatility (signed_error), comparator error minus affine error (gain), gain relative to comparator error (percent), monthly affine wins and pointwise 95% circular block percentile bounds (lower, upper). All errors are annualized volatility percentage points. Blank fields indicate the affine reference itself. The [replay](../scripts/07-generalization/volatility.py) uses the original sample after the ten comparisons were completed. These intervals have no multiplicity correction.

## Closing experiment

The [monthly loss panel](../data/07-generalization/curvature-monthly.csv) gives average absolute volatility errors in annualized percentage points by calibration (raw, median, mean) and model. Logarithmic is the flat full-matrix blend, cubic adds the first curvature term, affine is the exact affine mean, scalar_geometric blends each fund separately, recent uses 63 sessions and arithmetic averages covariances. The [seven tests](../data/07-generalization/curvature-tests.csv) report control minus candidate error before and after calibration, gain as a percent of calibrated control loss, candidate wins and half-sample gains. Columns p and holm with suffixes 3, 6 or 12 report raw and adjusted two-sided probabilities by block length. Lower and upper are pointwise six-month-block 95% basic limits. See the [design](curvature-protocol.md).
