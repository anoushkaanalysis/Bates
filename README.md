# Bates

A scenario generator for portfolio optimisation. It simulates joint asset returns from a regime-switching Bates model (Heston stochastic volatility plus Merton jumps), with a t-copula for cross-asset dependence, and returns an equal-probability matrix of terminal returns that you can feed into a scenario-based optimiser.

The reason for building it this way: mean-variance inputs throw away exactly the things that hurt portfolios, which are fat tails, volatility clustering, jumps, and correlations that rise in a crisis. Here each of those is modelled explicitly, and the optimiser sees them through the scenarios rather than through a covariance matrix.

## The model

There are K regimes (say expansion, slowdown, crisis) and N assets. A Markov chain with transition matrix P picks the regime at each time step. All parameters below carry a regime index k, which I leave off to keep the notation readable.

For asset i, with X = log S:

$$dX_i = \left(\mu_i - c_i - \tfrac12 v_i\right)dt + \sqrt{v_i}\,dW_i + dJ_i + \beta_i\,dJ^{c}$$

$$dv_i = \kappa_i(\theta_i - v_i)\,dt + \xi_i\sqrt{v_i}\,dW_i^{v}, \qquad \mathrm{corr}(dW_i, dW_i^{v}) = \rho_i$$

The variance v_i is Heston: it mean-reverts to θ_i at speed κ_i with vol-of-vol ξ_i, and ρ_i < 0 gives the leverage effect (prices fall, vol rises). The variance state is continuous across regime switches. Only its target θ, speed κ and the other parameters change when the regime changes, so volatility doesn't snap to a new level the moment the regime flips.

J_i is an idiosyncratic compound Poisson process. Jumps arrive at rate λ_i and have log-size N(μ_j, σ_j²). J^c is a common jump process with rate λ_c and size N(μ_jc, σ_jc²), and asset i takes β_i times each common jump. Common jumps are how the model produces market-wide crashes where everything moves at once. The loadings β can be negative, so gold or bonds can rally when equities jump down.

The compensator

$$c_i = \lambda_i\left(e^{\mu_j + \sigma_j^2/2} - 1\right) + \lambda_c\left(e^{\beta_i\mu_{jc} + \beta_i^2\sigma_{jc}^2/2} - 1\right)$$

is subtracted from the drift so that, within a single regime, E[S_t/S_0] = e^{μt} regardless of the jump parameters. So μ is the expected return, and the jump and vol settings only change the shape of the distribution.

## Dependence

Cross-asset dependence enters in two places.

The return shocks Z are drawn from a t-copula with correlation matrix R_k and ν_k degrees of freedom. Draw g ~ N(0, R_k) and w ~ χ²_ν/ν, form t = g/√w (a multivariate t), then set Z_i = Φ⁻¹(F_ν(t_i)). Each Z_i is standard normal, so the diffusive marginals stay Gaussian, but the joint behaviour has t-style tail dependence: extreme moves in one asset make extreme moves in the others more likely. Small ν means strong tail dependence, and ν is estimated per regime, so crisis can be fat-tailed while expansion is close to Gaussian.

The variance shocks are Gaussian with a separate correlation matrix R^v_k, so volatilities rise together across assets.

Dependence can also be anchored to an external factor F (a rank-Gaussianised series, for example a macro or market factor). The shock then becomes Z = bF + √(1−b²)·Z_indep, with b the loading of each asset on the factor in that regime.

## Discretisation

Variance is stepped with Andersen's quadratic-exponential (QE) scheme, which stays positive and handles the Feller-violating parameter sets typical of equity data (2κθ < ξ²) without the bias you get from truncating an Euler step.

Given v_t, the exact conditional mean and variance of v_{t+Δ} are

$$m = \theta + (v_t - \theta)e^{-\kappa\Delta}, \qquad s^2 = \frac{v_t\xi^2 e^{-\kappa\Delta}(1-e^{-\kappa\Delta})}{\kappa} + \frac{\theta\xi^2(1-e^{-\kappa\Delta})^2}{2\kappa}$$

and ψ = s²/m². When ψ ≤ 1.5, v_{t+Δ} = a(b + Z_v)² with a, b chosen to match m and s². When ψ is larger, it uses a mixture of a point mass at zero (probability (ψ−1)/(ψ+1)) and an exponential tail, again matching m and s². The log price is then updated with the QE coefficients, which handle the correlation ρ and the −v/2 drift using both v_t and v_{t+Δ}. The jump terms are added on top. An Euler full-truncation option is there for comparison.

The default is 252 daily steps, one year, and a scenario is the terminal simple return e^{X_T} − 1 for each asset.

## What comes out

For each of n paths the simulator records terminal returns, realised vol (the square root of ∫v dt / T), maximum drawdown along the path, jump counts, and the fraction of time spent in each regime.

The scenario set stacks these into a matrix with one row per path and probability 1/n each. The first N columns are asset returns. The extra columns are the equal-weighted market return, average realised vol, worst drawdown, total jump count, and regime occupancy. The equal prior is there so you can reweight scenarios (for example by entropy pooling) to express views, including views on regimes or vol, which you can't state with a plain covariance matrix. For CVaR optimisation you can use the return columns directly with the weights as they are.

Stress scenarios come from pinning the regime path, e.g. holding the crisis regime for twelve months starting from crisis-level variance.

## Calibration

Parameters are estimated from daily returns r and smoothed regime probabilities γ (T × K, e.g. from an HMM). Every statistic is weighted by γ_k, so each regime uses all the data in proportion to how likely it was to be in that regime.

Jumps are separated first. A local vol estimate comes from bipower variation, σ_t² = (π/2)|r_t||r_{t−1}| averaged over a 21-day window, and a day is flagged as a jump if |r_t| > 4σ_t. Jump days are zeroed to give the diffusive returns, and rolling realised variance of those gives a proxy for v_t.

- θ is the weighted mean of realised variance.
- κ comes from a weighted AR(1) regression on non-overlapping window variances: v_{t+1} = a + b·v_t + ε, then κ = −ln b / (window·Δ). Realised variance is a noisy measure of v, with variance about 2v²/w for a w-day window, and noise in the regressor biases b towards zero. So b is divided by a reliability ratio (signal variance over total variance of the regressor, floored at 0.2).
- ξ² is the scaled residual variance of that regression, minus the part explained by measurement noise.
- ρ is the weighted correlation between diffusive returns and changes in realised variance.
- λ and (μ_j, σ_j) are the weighted jump frequency and the weighted mean and variance of flagged jump returns. Regimes with almost no jumps fall back to a zero mean and a size scaled to local vol.
- Common jumps are days when at least max(50%, 2/N) of assets jump together. λ_c is their frequency, the jump size is the cross-sectional mean return on those days, and β_i is each asset's average move on those days relative to the pooled average, clipped to [−2, 3].
- The copula is fit on diffusive returns standardised by local vol. Correlation comes from Kendall's τ via R_ij = sin(πτ_ij/2), which is robust to fat tails. Each regime's matrix is shrunk toward the pooled one with weight n_k/(n_k + 250) and projected to the nearest positive semi-definite correlation matrix. ν is chosen per regime by maximising the t-copula likelihood over a grid from 3 to 30, using rank pseudo-observations.

Feller can optionally be enforced by capping ξ at 0.99·√(2κθ).

## Hitting target returns

The calibrated drift is usually not what you want to feed an optimiser, since you typically have your own expected-return view m_i. It's applied in two steps.

First, regime drifts are shifted by a common amount so that the stationary-probability-weighted average equals m, keeping the spread between regimes (so crisis stays negative relative to expansion).

Second, a pilot simulation measures what the model really delivers, log E[e^{X_T}]. The jump compensators, regime mixing and the variance dynamics all make this differ from the nominal drift. A constant per-asset offset c_i = (m_i·T − realised_i)/T is added to the drift, so that E[S_T/S_0] = e^{mT} in the full simulation, and diagnostics check the error.

## Hitting target correlations

The copula correlation is not the correlation of simulated returns. Stochastic vol mixes the scale of shocks, and idiosyncratic jumps add variance to individual assets that no other asset sees, so realised correlation comes out lower than R.

There's a hard ceiling. In a given regime, with per-unit-time variance

$$\mathrm{var}_i = \theta_i + \lambda_i(\mu_j^2 + \sigma_j^2) + \beta_i^2\lambda_c(\mu_{jc}^2 + \sigma_{jc}^2),$$

the largest achievable correlation between i and j is

$$\rho^{\max}_{ij} = \frac{\sqrt{\theta_i\theta_j} + \beta_i\beta_j\lambda_c(\mu_{jc}^2 + \sigma_{jc}^2)}{\sqrt{\mathrm{var}_i\,\mathrm{var}_j}}$$

because only the diffusive and common-jump parts can co-move. If a target correlation sits above this, no copula will reach it. You need less idiosyncratic jump variance or heavier common-jump loadings.

When the target is feasible, the solver runs a pilot simulation in a single regime, compares realised and target correlations, and updates R (and R^v) by the damped difference, then re-projects to a valid correlation matrix. It stops at the tolerance, or when progress stalls, and warns if the copula correlation is pinned near ±1.

## Caveats

The regime path is exogenous: regimes don't react to returns. Jumps are lognormal and the copula is a single t-copula per regime. Returns are simulated over the full horizon in one pass with the Python time loop, so very large path counts will be slow. The calibration leans on realised-variance proxies and smoothed regime probabilities, so it inherits whatever errors your regime model has.

Running the file directly executes a six-asset, three-regime demo covering the ceiling check, drift targeting, correlation inversion, and a 12-month crisis stress.
