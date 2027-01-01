# VII · Machine learning and generalization

[Category data](../../data/07-generalization/) · [Project guide](../../README.md)

The shared runner trains the network and scores the external baskets. See the [monthly universe comparisons](../../data/07-generalization/final-universes.csv).

Run commands from the repository root.


## Final experiments

[9](https://az9713.github.io/riemannian-equity-dynamics/methods.html#final-9), [10](https://az9713.github.io/riemannian-equity-dynamics/methods.html#final-10). Run `python scripts/shared-final/final_batch.py` for the complete family. See the [shared code](../shared-final/final_batch.py), [monthly losses](../../data/shared-final/final-ledger.csv) and [tests](../../data/shared-final/final-tests.csv).

## Exploratory follow-up to experiment 10

Run `python scripts/07-generalization/volatility.py` to check the [summary](../../data/07-generalization/volatility-summary.csv) and [monthly basket errors](../../data/07-generalization/volatility-baskets.csv) against the [source matrices](../../data/shared-final/final-matrices.csv). See the [report](https://az9713.github.io/riemannian-equity-dynamics/final-report.html#benchmarks) for interpretation.
