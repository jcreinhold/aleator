# Statistical Rigor Analysis for NUTS Sampler

## Executive Summary

The NUTS sampler in aleator-py exhibits critical failures in recovering known posterior distributions. Samples collapse to boundary values (near 0) for Beta-Bernoulli models when the true posterior mean is 0.643. This indicates fundamental issues with either:

1. Transform handling (logit for Beta)
2. Gradient computation in autodiff
3. Jacobian adjustments

## 1. Beta-Bernoulli Conjugate Model

### Mathematical Derivation

**Model Specification:**

```
Prior: θ ~ Beta(α, β) with α = 2, β = 2
Likelihood: yᵢ ~ Bernoulli(θ) for i = 1, ..., n
Data: y = [1, 1, 0, 1, 0, 1, 1, 0, 1, 1] (7 successes, 3 failures)
```

**Posterior Derivation:**

```
π(θ|y) ∝ π(θ) × L(y|θ)
       ∝ θ^(α-1)(1-θ)^(β-1) × θ^s(1-θ)^(n-s)
       ∝ θ^(α+s-1)(1-θ)^(β+n-s-1)
       = Beta(α + s, β + n - s)
       = Beta(2 + 7, 2 + 3)
       = Beta(9, 5)
```

**Analytical Moments:**

```
E[θ|y] = α'/(α' + β') = 9/14 ≈ 0.6429
Var[θ|y] = α'β'/[(α'+β')²(α'+β'+1)] = 45/(196×15) ≈ 0.0153
SD[θ|y] = √0.0153 ≈ 0.1237
```

**95% Credible Interval (using Beta quantiles):**

```
CI₉₅ = [Beta⁻¹(0.025; 9, 5), Beta⁻¹(0.975; 9, 5)]
     = [0.3795, 0.8497]
```

### NUTS Failure Analysis

**Observed Behavior:**

- Samples collapse to ~10⁻⁷ instead of 0.643
- Unique values < 50 out of 200 samples (severe autocorrelation)
- Mean = 0.345 with SD = 0.477 (bimodal at 0 and 1)

**Root Cause - Transform Issue:**

The Beta distribution requires constrained support [0, 1]. NUTS uses unconstrained space via logit transform:

```
Unconstrained: η = logit(θ) = log(θ/(1-θ))
Constrained: θ = sigmoid(η) = 1/(1 + exp(-η))
```

**Jacobian Adjustment:**

```
log|dθ/dη| = log(θ(1-θ)) = log(θ) + log(1-θ)
```

The collapsed samples suggest the Jacobian is incorrectly computed or applied.

## 2. Normal-Normal Conjugate Model

### Mathematical Derivation

**Model (Known Variance):**

```
Prior: μ ~ N(μ₀, τ₀²) with μ₀ = 0, τ₀ = 10
Likelihood: yᵢ ~ N(μ, σ²) with σ = 1
Data: y = [1.0]
```

**Posterior via Precision Weighting:**

```
Precision: λ = 1/σ² = 1, λ₀ = 1/τ₀² = 0.01
Post. precision: λₙ = λ₀ + nλ = 0.01 + 1 = 1.01
Post. mean: μₙ = (λ₀μ₀ + nλȳ)/λₙ = (0 + 1×1)/1.01 ≈ 0.990
Post. variance: τₙ² = 1/λₙ ≈ 0.990
Post. std: τₙ ≈ 0.995
```

**NUTS Results:**

- Observed mean: 0.384 (should be 0.990)
- Observed std: 0.866 (should be 0.995)
- 6 divergences indicate numerical issues

## 3. Monte Carlo Error Bounds

### Theoretical Framework

For MCMC samples {θ₁, ..., θₙ} with effective sample size ESS:

**Monte Carlo Standard Error:**

```
SE_MC(θ̄) = σ/√ESS
where ESS = n/(1 + 2∑ₖ ρₖ)
```

**Convergence Rate:**

```
E[|θ̄ₙ - E[θ|y]|] = O(1/√ESS)
```

**Required Sample Size for ε-accuracy (95% confidence):**

```
ESS ≥ (1.96σ/ε)²
```

For Beta(9, 5) with σ = 0.124 and ε = 0.01:

```
ESS ≥ (1.96 × 0.124 / 0.01)² ≈ 590
```

### Actual Performance

**Effective Sample Size Issues:**

- ESS ≈ 1 for Beta-Bernoulli (samples stuck)
- ESS/n < 0.1 (should be > 0.5 for good mixing)

## 4. Statistical Test Specifications

### Convergence Tests

**1. Mean Convergence (Z-test):**

```python
def test_mean_convergence(samples, true_mean, confidence=0.99):
    """
    H₀: E[samples] = true_mean
    Test statistic: Z = (x̄ - μ₀)/(SE_MC)
    Critical value: z_α/2 for two-tailed test
    """
    mc_se = monte_carlo_standard_error(samples)
    z_critical = stats.norm.ppf(1 - (1-confidence)/2)
    tolerance = z_critical * mc_se
    return abs(np.mean(samples) - true_mean) < tolerance
```

**2. Distribution Test (Kolmogorov-Smirnov):**

```python
def test_distribution(samples, theoretical_dist, significance=0.01):
    """
    H₀: samples ~ theoretical_dist
    Test statistic: D = sup|F_n(x) - F(x)|
    """
    ks_stat, p_value = stats.kstest(samples, theoretical_dist.cdf)
    return p_value > significance
```

**3. Stationarity Test (Geweke):**

```python
def geweke_test(samples, first_frac=0.1, last_frac=0.5):
    """
    Compare means of first 10% and last 50% of chain
    Z = (μ₁ - μ₂)/√(σ₁²/n₁ + σ₂²/n₂)
    """
    n = len(samples)
    n1 = int(n * first_frac)
    n2 = int(n * last_frac)

    first = samples[:n1]
    last = samples[-n2:]

    z = (np.mean(first) - np.mean(last)) / np.sqrt(
        np.var(first)/n1 + np.var(last)/n2
    )
    return abs(z) < 1.96  # 95% confidence
```

## 5. Gradient Verification

### Finite Difference Check

For log probability L(θ):

```
∂L/∂θ ≈ [L(θ + ε) - L(θ - ε)]/(2ε)
```

For Beta-Bernoulli with θ = 0.5:

```
L(θ) = log[Beta(θ; 9, 5)]
     = (9-1)log(θ) + (5-1)log(1-θ) + const
     = 8log(0.5) + 4log(0.5) + const
     = -8.318

∂L/∂θ = 8/θ - 4/(1-θ)
      = 8/0.5 - 4/0.5 = 16 - 8 = 8
```

## 6. Required Fixes

### 1. Transform Handling

```rust
// In autodiff/distributions/continuous.rs
impl Beta {
    fn transform(&self) -> Transform {
        // Ensure logit transform with correct Jacobian
        Transform::Logit {
            jacobian_adjustment: |theta| {
                theta.log() + (1.0 - theta).log()
            }
        }
    }
}
```

### 2. Gradient Computation

```rust
// Verify gradient computation for transformed parameters
fn compute_gradient_transformed(eta: f64) -> f64 {
    let theta = sigmoid(eta);
    let grad_theta = compute_gradient_constrained(theta);
    let jacobian = theta * (1.0 - theta);
    grad_theta * jacobian
}
```

### 3. Statistical Tolerance Updates

```python
# Updated test with proper tolerances
def test_beta_bernoulli():
    # ... sampling code ...

    # Calculate rigorous bounds
    ess = effective_sample_size(samples)
    mc_se = np.std(samples, ddof=1) / np.sqrt(ess)

    # Use 3-sigma for 99.7% confidence
    tolerance = 3 * mc_se

    # Require minimum ESS for validity
    assert ess > 100, f"ESS too low: {ess}"

    # Test convergence
    assert abs(mean - 0.6429) < tolerance
```

## 7. Programmatic Verification Pipeline

```python
class RigorousStatisticalTest:
    def __init__(self, model, analytical_posterior):
        self.model = model
        self.analytical = analytical_posterior

    def verify_sampling(self, samples):
        """Complete verification pipeline."""
        results = {
            "gradient_check": self.verify_gradients(),
            "transform_check": self.verify_transforms(),
            "mean_convergence": self.test_mean(samples),
            "distribution_test": self.test_distribution(samples),
            "stationarity": self.test_stationarity(samples),
            "ess_adequate": self.test_ess(samples),
        }
        return all(results.values()), results

    def verify_gradients(self):
        """Finite difference gradient verification."""
        # Implementation here
        pass

    def verify_transforms(self):
        """Verify transform Jacobians."""
        # Implementation here
        pass
```

## 8. Recommendations

1. **Immediate Actions:**
   - Fix logit transform Jacobian in autodiff
   - Verify gradient computation for constrained parameters
   - Add gradient checks to test suite

2. **Test Improvements:**
   - Implement ESS-based tolerances
   - Add Geweke stationarity tests
   - Include transform verification tests

3. **Monitoring:**
   - Track ESS/n ratio (target > 0.5)
   - Monitor divergence rate (target < 1%)
   - Log transform space diagnostics

## Appendix: Key Formulas

**Effective Sample Size:**

```
ESS = n / (1 + 2∑ₖ₌₁ᴷ ρₖ)
```

**Monte Carlo Standard Error:**

```
SE_MC = σ/√ESS
```

**Confidence Interval for Mean:**

```
CI = x̄ ± z_{α/2} × SE_MC
```

**Kolmogorov-Smirnov Statistic:**

```
D_n = sup_x |F_n(x) - F(x)|
```

**Geweke Diagnostic:**

```
Z = (μ_A - μ_B)/√(σ²_A/n_A + σ²_B/n_B)
```
