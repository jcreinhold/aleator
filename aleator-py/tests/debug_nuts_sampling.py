"""Diagnostic tests to debug NUTS sampling issues.

This module creates comprehensive diagnostics to understand:
1. Graph compilation and execution
2. Gradient computation correctness
3. Parameter transform handling
4. Step-by-step NUTS execution
"""

import numpy as np
import pytest
from scipy import stats

import aleator as al
from aleator.lazy_distributions import Bernoulli, Beta, Normal
from aleator.recording_context import RecordingContext


def test_beta_model_compilation():
    """Test that Beta-Bernoulli model compiles correctly and produces expected graph."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: Beta-Bernoulli Model Compilation")
    print("=" * 60)
    
    # Simple model
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    # Record model
    recording_ctx = RecordingContext()
    model(recording_ctx)
    
    print("\nRecording Context Structure:")
    json_spec = recording_ctx.to_json()
    print(f"JSON spec type: {type(json_spec)}")
    print(f"JSON spec (first 200 chars): {str(json_spec)[:200]}...")
    
    # Parse JSON if it's a string
    import json
    if isinstance(json_spec, str):
        try:
            spec_dict = json.loads(json_spec)
            print(f"Parsed JSON keys: {list(spec_dict.keys())}")
            
            if 'samples' in spec_dict:
                print(f"Number of sample statements: {len(spec_dict['samples'])}")
                for i, sample in enumerate(spec_dict['samples']):
                    print(f"  Sample {i}: {sample}")
            
            if 'observations' in spec_dict:
                print(f"Number of observations: {len(spec_dict['observations'])}")
                for i, obs in enumerate(spec_dict['observations']):
                    print(f"  Observation {i}: {obs}")
        except json.JSONDecodeError as e:
            print(f"JSON parsing failed: {e}")
    else:
        # If it's already a dict
        print(f"JSON spec keys: {list(json_spec.keys())}")
    
    # Create lazy program
    lazy_program = al.LazyProgram.from_json(json_spec)
    print(f"\nLazy program created successfully: {type(lazy_program)}")
    
    # Test forward execution
    try:
        forward_result = lazy_program.log_prob([0.5])  # Test with theta = 0.5
        print(f"Forward log_prob([0.5]) = {forward_result}")
    except Exception as e:
        print(f"Forward execution failed: {e}")
    
    return lazy_program


def test_gradient_computation():
    """Test gradient computation for Beta-Bernoulli model."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: Gradient Computation")
    print("=" * 60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test gradient computation at various points
    test_points = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    print("\nGradient Analysis:")
    print("theta  | log_prob | gradient | expected_grad")
    print("-" * 50)
    
    for theta in test_points:
        try:
            # Compute gradient
            log_prob, gradient = lazy_program.log_prob_and_gradient([theta])
            
            # Expected analytical gradient for Beta(2,2) + Bernoulli([1,0,1])
            # Prior: log p(θ) = log(Beta(θ; 2, 2)) = log(6θ(1-θ)) = log(6) + log(θ) + log(1-θ)
            # Likelihood: log L(θ) = 2*log(θ) + 1*log(1-θ)
            # Total: log(6) + 3*log(θ) + 2*log(1-θ)
            # Gradient: d/dθ = 3/θ - 2/(1-θ)
            expected_grad = 3/theta - 2/(1-theta)
            
            print(f"{theta:5.1f}  | {log_prob:8.3f} | {gradient[0]:8.3f} | {expected_grad:8.3f}")
            
        except Exception as e:
            print(f"{theta:5.1f}  | ERROR: {e}")


def test_parameter_transforms():
    """Test parameter transforms and Jacobian adjustments."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: Parameter Transforms")
    print("=" * 60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Test both constrained and unconstrained space
    print("\nTesting constrained space [0, 1]:")
    constrained_points = [0.1, 0.3, 0.5, 0.7, 0.9]
    
    for theta in constrained_points:
        try:
            log_prob = lazy_program.log_prob([theta])
            print(f"  θ = {theta:.1f}, log_prob = {log_prob:.4f}")
        except Exception as e:
            print(f"  θ = {theta:.1f}, ERROR: {e}")
    
    print("\nTesting transform consistency:")
    # If NUTS uses logit transform: θ = sigmoid(φ), φ = logit(θ)
    for theta in [0.3, 0.5, 0.7]:
        phi = np.log(theta / (1 - theta))  # logit transform
        theta_back = 1 / (1 + np.exp(-phi))  # sigmoid transform
        print(f"  θ = {theta:.3f} -> φ = {phi:.3f} -> θ = {theta_back:.3f}")


def test_nuts_single_steps():
    """Test individual NUTS steps to understand sampling behavior."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: NUTS Single Steps")
    print("=" * 60)
    
    def model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 0, 1])

    recording_ctx = RecordingContext()
    model(recording_ctx)
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)
    
    # Create NUTS sampler
    nuts = al.NUTS.from_lazy_program(lazy_program)
    
    print("\nInitial short sampling run:")
    results = nuts.sample(warmup=10, samples=10)
    samples = np.array([s[0] for s in results.samples])
    
    print(f"Samples: {samples}")
    print(f"Range: [{samples.min():.3f}, {samples.max():.3f}]")
    print(f"Mean: {samples.mean():.3f}")
    print(f"Std: {samples.std():.3f}")
    
    # Check if samples are stuck at boundaries
    boundary_samples = np.sum((samples < 0.01) | (samples > 0.99))
    print(f"Boundary samples (< 0.01 or > 0.99): {boundary_samples}/{len(samples)}")
    
    # Check for repeated values (indicating stuck chain)
    unique_samples = len(np.unique(samples))
    print(f"Unique samples: {unique_samples}/{len(samples)}")


def test_simple_normal_vs_beta():
    """Compare Normal vs Beta parameter behavior."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: Normal vs Beta Comparison")
    print("=" * 60)
    
    # Normal model (unconstrained)
    def normal_model(ctx):
        mu = ctx.sample("mu", Normal(0.0, 1.0))
        ctx.observe("y", Normal(mu, 1.0), [1.0])
    
    # Beta model (constrained)  
    def beta_model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1])
    
    for name, model_func in [("Normal", normal_model), ("Beta", beta_model)]:
        print(f"\n{name} Model:")
        
        recording_ctx = RecordingContext()
        model_func(recording_ctx)
        json_spec = recording_ctx.to_json()
        lazy_program = al.LazyProgram.from_json(json_spec)
        nuts = al.NUTS.from_lazy_program(lazy_program)
        
        # Short sampling
        results = nuts.sample(warmup=50, samples=100)
        samples = np.array([s[0] for s in results.samples])
        
        print(f"  Samples range: [{samples.min():.3f}, {samples.max():.3f}]")
        print(f"  Mean: {samples.mean():.3f}")
        print(f"  Std: {samples.std():.3f}")
        print(f"  Unique values: {len(np.unique(samples))}/{len(samples)}")
        
        # Autocorrelation estimate
        autocorr = np.corrcoef(samples[:-1], samples[1:])[0, 1]
        print(f"  Lag-1 autocorrelation: {autocorr:.3f}")


def test_beta_prior_vs_posterior():
    """Test Beta distribution sampling with and without data."""
    print("\n" + "=" * 60)
    print("DIAGNOSTICS: Beta Prior vs Posterior")
    print("=" * 60)
    
    # Prior only (should sample from Beta(2, 2))
    def prior_model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
    
    # With data (posterior should be Beta(4, 3))
    def posterior_model(ctx):
        theta = ctx.sample("theta", Beta(2.0, 2.0))
        ctx.observe("y", Bernoulli(theta), [1, 1, 0])
    
    for name, model_func, expected_mean in [
        ("Prior Beta(2,2)", prior_model, 0.5), 
        ("Posterior Beta(4,3)", posterior_model, 4/7)
    ]:
        print(f"\n{name} (expected mean = {expected_mean:.3f}):")
        
        recording_ctx = RecordingContext()
        model_func(recording_ctx)
        json_spec = recording_ctx.to_json()
        lazy_program = al.LazyProgram.from_json(json_spec)
        nuts = al.NUTS.from_lazy_program(lazy_program)
        
        results = nuts.sample(warmup=100, samples=500)
        samples = np.array([s[0] for s in results.samples])
        
        empirical_mean = samples.mean()
        print(f"  Empirical mean: {empirical_mean:.3f}")
        print(f"  Error: {abs(empirical_mean - expected_mean):.3f}")
        print(f"  Std: {samples.std():.3f}")
        
        # Simple ESS estimate
        autocorr = np.corrcoef(samples[:-1], samples[1:])[0, 1] if len(samples) > 1 else 0
        ess_approx = len(samples) / (1 + 2 * max(0, autocorr))
        print(f"  Approximate ESS: {ess_approx:.0f} ({ess_approx/len(samples):.1%})")


if __name__ == "__main__":
    """Run all diagnostic tests."""
    test_beta_model_compilation()
    test_gradient_computation()
    test_parameter_transforms()
    test_nuts_single_steps()
    test_simple_normal_vs_beta()
    test_beta_prior_vs_posterior()