# Final batch protocol

The 120 forecast months are January 2017 through December 2026. Positive paired gains favor the candidate. Use one-sided six-month circular block tests with 100,000 paired replicates, seed 9713 and Holm correction over these ten contrasts. Use three and twelve months for sensitivity. Report other models as diagnostics. The comparisons are retrospective.

1. MAG 7 transitions at 25% annual volatility, Brier loss. Options and credit with intrinsic motion versus the same inputs with flat motion.
2. Same transitions. Six-scale affine dispersion plus levels versus levels.
3. Same transitions. Spectrum and subspace rotation plus levels versus levels.
4. Monthly matrix Stein loss. Intrinsic random-walk Kalman filter versus a log-Euclidean filter.
5. Frequency of daily basket log returns below minus 3%. Average daily Brier loss. Student t Fisher-scoring distribution versus Gaussian with matched covariance.
6. Same transitions. Rolling persistence summaries plus levels versus levels.
7. Distribution of the next monthly covariance. Log-matrix energy score. Intrinsic mean-reverting diffusion versus log-Euclidean diffusion.
8. MAG 7 joint Stein loss. Bures-Wasserstein versus affine-invariant blending, both at 25% recent weight.
9. MAG 7 joint Stein loss. Tangent spectral network versus a matched conventional spectral network, trained on multiple universes.
10. External validation. Affine-invariant versus arithmetic absolute volatility error averaged equally over three external fund groups.
