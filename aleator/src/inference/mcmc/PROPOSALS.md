# MCMC Proposal Distributions in Aleator

## Overview

This document provides mathematical justification for the MCMC proposal distributions used in Aleator. All proposals are designed to maintain detailed balance while maximizing efficiency.

## Key Requirements

For Metropolis-Hastings to converge to the correct posterior distribution, proposals must satisfy:

1. **Irreducibility**: Any parameter value must be reachable from any other value
2. **Aperiodicity**: The chain shouldn't get stuck in cycles
3. **Detailed Balance**: π(θ)P(θ→θ') = π(θ')P(θ'→θ)

When using symmetric proposals where q(θ'|θ) = q(θ|θ'), the MH acceptance ratio simplifies to:

```
α = min(1, π(θ')/π(θ))
```

## Distribution-Specific Proposals

### Normal Distribution

**Method**: Gaussian random walk

```
θ' ~ N(θ, σ²)
```

- **Symmetry**: Trivially symmetric due to Gaussian properties
- **Optimal acceptance**: ~44% for 1D (Roberts & Rosenthal, 2001)
- **Step size**: σ ≈ 2.38 × posterior standard deviation

### Bernoulli Distribution

**Method**: Deterministic flip

```
θ' = 1 - θ
```

- **Symmetry**: P(0→1) = P(1→0) = 1
- **Efficiency**: Explores both states every 2 iterations on average
- **Standard**: Used in Gibbs sampling for binary variables

### Beta Distribution

**Method**: Logit-normal random walk

```
logit(θ') ~ N(logit(θ), σ²)
θ' = logit⁻¹(logit(θ) + ε), where ε ~ N(0, σ²)
```

- **Constrained**: Always produces values in (0,1)
- **Boundary behavior**: Better mixing near 0 and 1
- **Jacobian**: Cancels when using log-densities consistently

### Gamma Distribution

**Method**: Log-normal random walk

```
log(θ') ~ N(log(θ), σ²)
θ' = exp(log(θ) + ε), where ε ~ N(0, σ²)
```

- **Constrained**: Always produces θ' > 0
- **Scale invariance**: Works well for parameters varying over orders of magnitude
- **Standard**: Used in Stan, BUGS, JAGS

### Uniform Distribution

**Method**: Reflected Gaussian walk

```
θ* ~ N(θ, σ²)
θ' = reflect(θ*, [a,b])
```

- **Reflection**: Maintains detailed balance at boundaries
- **Efficiency**: Step size scaled by range (b-a)
- **Reference**: Neal (2003) reflection method

### Categorical Distribution

**Method**: Uniform selection

```
θ' ~ Uniform({0, 1, ..., K-1})
```

- **Symmetry**: P(i→j) = 1/K for all i,j
- **Irreducibility**: Can reach any state in one step
- **Standard**: Optimal for discrete uniform proposals

## Implementation Notes

1. **Numerical Stability**: All implementations include safeguards against:
   - log(0) errors
   - Overflow in exponentials
   - Boundary issues for constrained parameters

2. **Performance**: Function pointers enable zero-overhead dispatch in hot loops

3. **Extensibility**: New distributions can define custom proposals via the `MCMCProposal` trait

## References

- Roberts, G. O., & Rosenthal, J. S. (2001). Optimal scaling for various Metropolis-Hastings algorithms. Statistical Science, 16(4), 351-367.
- Neal, R. M. (2003). Slice sampling. Annals of Statistics, 31(3), 705-741.
- Gelman, A., Carlin, J. B., Stern, H. S., Dunson, D. B., Vehtari, A., & Rubin, D. B. (2013). Bayesian data analysis (3rd ed.). Chapman & Hall/CRC.
- Carpenter, B., et al. (2017). Stan: A probabilistic programming language. Journal of Statistical Software, 76(1).
- Liu, J. S. (2001). Monte Carlo strategies in scientific computing. Springer.
- Brooks, S., Gelman, A., Jones, G., & Meng, X. L. (Eds.). (2011). Handbook of Markov chain Monte Carlo. CRC Press.
