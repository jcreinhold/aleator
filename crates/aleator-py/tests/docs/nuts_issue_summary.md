# NUTS Sampler Critical Issue Summary

## Executive Summary

The NUTS sampler in aleator-py exhibits a **critical failure** in sampling from constrained distributions (Beta, Gamma, etc.). Samples collapse to boundary values (near 0) instead of exploring the true posterior. This affects all models with constrained parameters.

## Root Cause Analysis

### Symptom

- Beta-Bernoulli model with true posterior mean 0.643 produces samples at ~10⁻⁷
- Effective Sample Size (ESS) = 1 out of 5000+ samples
- All samples identical or near-identical (stuck at transformed boundary)

### Diagnosis

The issue appears to be in the transform/gradient interaction:

1. **Transform System**: Beta uses `SigmoidTransform` for unit interval constraint
   - Forward: `θ = sigmoid(η) = 1/(1 + exp(-η))`
   - Inverse: `η = logit(θ) = log(θ/(1-θ))`
   - Jacobian: `log|dθ/dη| = log(θ(1-θ))`

2. **Failure Mode**: When NUTS operates in unconstrained space:
   - Initial η → large negative values
   - sigmoid(η) → near 0
   - Gradients vanish due to sigmoid saturation
   - NUTS cannot move away from boundary

3. **Evidence**:
   ```
   Initial θ = 0.5 → samples at 6.16e-05
   Initial θ = 0.1 → samples at 2.29e-07
   Initial θ = 0.9 → samples at 6.32e-07
   ```
   All initial values collapse to near-zero, indicating systematic transform failure.

## Impact Assessment

### Affected Distributions

- **Beta**: Complete failure (samples at ~0 instead of true values)
- **Gamma**: Likely affected (positive constraint via ExpTransform)
- **Uniform**: Affected when bounds are constrained
- **Normal**: Works (no transform needed)

### Severity: **CRITICAL**

- Makes NUTS unusable for most Bayesian models
- Affects all hierarchical models with constrained hyperparameters
- No workaround available without fixing core issue

## Mathematical Verification

### Beta-Bernoulli Test Case

**Model**:

```
Prior: θ ~ Beta(2, 2)
Data: [1,1,0,1,0,1,1,0,1,1] (7 successes, 3 failures)
Posterior: θ|y ~ Beta(9, 5)
```

**Analytical Results**:

- E[θ|y] = 9/14 = 0.6429
- Var[θ|y] = 45/(196×15) = 0.0153
- SD[θ|y] = 0.1237
- 95% CI: [0.380, 0.850]

**NUTS Results**:

- Mean: 0.0000 (should be 0.6429)
- Std: 0.0000 (should be 0.1237)
- ESS: 1 (should be >1000)
- All samples: ~10⁻⁷

### Statistical Tests Implemented

1. **ESS Adequacy**: FAILED (ESS = 1, need >100)
2. **Mean Convergence**: FAILED (|0.0 - 0.64| > tolerance)
3. **Geweke Stationarity**: PASSED (trivially, all samples identical)
4. **KS Distribution Test**: FAILED (p < 0.001)

## Proposed Fix

### Short-term (Workaround)

None available - fundamental issue with transform system

### Long-term (Proper Fix)

1. **Fix Transform-Gradient Interaction**:

   ```rust
   // In autodiff backend
   fn compute_gradient_constrained(params: &[f64]) -> Vec<f64> {
       // Transform to constrained space
       let constrained = transform_forward(params);
   
       // Compute gradient in constrained space
       let grad_constrained = compute_gradient(constrained);
   
       // Apply chain rule with Jacobian
       let jacobian = compute_jacobian(params);
       grad_constrained * jacobian
   }
   ```

2. **Add Transform Validation**:
   - Check gradient flow through transforms
   - Verify Jacobian computations
   - Add gradient clipping for stability

3. **Implement Transform Tests**:
   ```python
   def test_transform_gradient_flow():
       # Test gradient propagation through transform
       for eta in [-10, -1, 0, 1, 10]:
           theta = sigmoid(eta)
           grad_theta = compute_gradient(theta)
           grad_eta = grad_theta * theta * (1 - theta)
           assert abs(grad_eta) > 1e-10
   ```

## Files Requiring Changes

1. **aleator/src/autodiff/nuts_adapter.rs**
   - Fix gradient computation with transforms

2. **aleator/src/autodiff/graph/backend/distributions.rs**
   - Ensure proper Jacobian adjustments

3. **aleator/src/transforms/mod.rs**
   - Verify SigmoidTransform implementation

4. **aleator-py/src/nuts/sampler.rs**
   - Check transform application in Python bindings

## Verification Strategy

### Immediate Tests

1. Print unconstrained values during sampling
2. Verify gradient magnitudes at boundaries
3. Check Jacobian computations

### Regression Tests

```python
# Minimal test for transform fix
def test_beta_transform_fixed():
    model = lambda ctx: ctx.sample("theta", Beta(2, 2))
    samples = run_nuts(model, n=100)
    assert 0.2 < np.mean(samples) < 0.8  # Beta(2,2) mean = 0.5
    assert np.std(samples) > 0.1  # Should have variation
```

## Recommendations

1. **Immediate**: Mark NUTS as experimental/broken for constrained distributions
2. **Priority 1**: Fix transform-gradient interaction in autodiff backend
3. **Priority 2**: Add comprehensive transform tests
4. **Priority 3**: Implement gradient monitoring/debugging tools

## References

- Stan transforms: https://mc-stan.org/docs/reference-manual/transforms.html
- NumPyro biject_to: https://num.pyro.ai/en/latest/transforms.html
- Hoffman & Gelman (2014): "The No-U-Turn Sampler"

## Conclusion

The NUTS implementation has a fundamental bug in handling constrained parameters through transforms. This makes it unusable for most practical Bayesian models. The issue is in the gradient computation through transforms, causing samples to collapse to boundary values. A proper fix requires correcting the transform-gradient chain rule implementation in the autodiff backend.
