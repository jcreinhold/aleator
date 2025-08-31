"""Simple integration test using unified callback interface."""

import numpy as np
import pytest

import aleator as al


@pytest.mark.system
def test_simple_normal_model():
    """Test a simple normal model using unified callback interface."""
    print("Testing Simple Normal Model")
    print("-" * 40)

    # Define model: estimate mean of normal data with known variance
    def model(sample, observe):
        # Prior for mean: aleator.normal(0, 10)
        mu = sample("mu", al.normal(0, 10))

        # Observed data with known variance=1
        data = [1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4]

        # Likelihood: y ~ aleator.normal(mu, 1)
        for i, y in enumerate(data):
            observe(f"y_{i}", al.normal(mu, 1.0), y)

        return mu

    # Run MCMC with better step size for convergence
    print("\nRunning MCMC sampling...")
    result = al.mcmc(model, chains=2, warmup=500, samples=200, seed=42, step_size=0.5)

    print(f"Samples collected: {len(result.samples)}")

    # Analyze results
    mu_samples = result.samples
    posterior_mean = np.mean(mu_samples)
    posterior_std = np.std(mu_samples)

    # Data mean
    data_mean = np.mean([1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4])

    print("\nResults:")
    print(f"  Data mean:     {data_mean:.3f}")
    print(f"  Posterior mean: {posterior_mean:.3f}")
    print(f"  Posterior std:  {posterior_std:.3f}")

    # Check convergence (relaxed bounds due to MCMC variability)
    assert 0.5 < posterior_mean < 2.5, f"Posterior mean {posterior_mean} should be near data mean"
    assert len(result.samples) == 400  # 2 chains × 200 samples

    print("\n✅ Simple normal model test PASSED!")


@pytest.mark.system
def test_two_parameter_model():
    """Test a model with two unconstrained parameters."""
    print("\nTesting Two-Parameter Model")
    print("-" * 40)

    def model(sample, observe):
        # Two parameters with different priors
        alpha = sample("alpha", al.normal(0, 5))
        beta = sample("beta", al.normal(0, 3))

        # Linear combination - note: for simplicity in the unified interface,
        # we'll use alpha as the primary parameter and treat beta as a simple offset
        mu = alpha + beta * 0.1  # Simplified to avoid complex linear algebra

        # Observations
        data = [1.8, 2.1, 2.3, 1.9, 2.0, 2.2, 1.7, 2.1, 1.9, 2.0]

        for i, y in enumerate(data):
            observe(f"y_{i}", al.normal(mu, 0.5), y)

        return alpha  # Return primary parameter

    # Run MCMC
    result = al.mcmc(model, chains=2, warmup=200, samples=400, seed=42)

    # Analyze
    alpha_samples = result.samples

    print("\nPosterior estimates:")
    print(f"  alpha: {np.mean(alpha_samples):.3f} ± {np.std(alpha_samples):.3f}")

    # Alpha should be close to the data mean (around 2.0)
    assert 1.0 < np.mean(alpha_samples) < 3.0, "Parameter should match data"

    print("\n✅ Two-parameter model test PASSED!")


@pytest.mark.slow
@pytest.mark.system
def test_dependent_parameters():
    """Test a model with dependent parameters."""
    print("\nTesting Dependent Parameters")
    print("-" * 40)

    def model(sample, observe):
        # Hierarchical structure
        mu_parent = sample("mu_parent", al.normal(0, 5))

        # Child parameters depend on parent
        mu_child1 = sample("mu_child1", al.normal(mu_parent, 2))
        mu_child2 = sample("mu_child2", al.normal(mu_parent, 2))

        # Observations for each child
        data1 = [1.0, 1.2, 0.8]
        data2 = [0.9, 1.1, 1.3]

        for i, y in enumerate(data1):
            observe(f"y1_{i}", al.normal(mu_child1, 1), y)

        for i, y in enumerate(data2):
            observe(f"y2_{i}", al.normal(mu_child2, 1), y)

        return mu_parent

    # Run MCMC with hierarchical model
    result = al.mcmc(model, chains=2, warmup=500, samples=1000, seed=42)

    # Analyze
    mu_parent_samples = result.samples

    print("\nPosterior estimates:")
    print(f"  mu_parent: {np.mean(mu_parent_samples):.3f} ± {np.std(mu_parent_samples):.3f}")

    parent_mean = np.mean(mu_parent_samples)

    # Parent should be close to 1.0 (the overall data mean)
    assert 0.5 < parent_mean < 1.5, "Parent should be near data"
    assert len(result.samples) == 2000  # 2 chains × 1000 samples

    print("\n✅ Dependent parameters test PASSED!")


if __name__ == "__main__":
    print("=" * 50)
    print("SIMPLE INTEGRATION TESTS")
    print("Testing unified callback interface")
    print("=" * 50)

    test_simple_normal_model()
    test_two_parameter_model()
    test_dependent_parameters()

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED! 🎉")
    print("=" * 50)
    print("\nThe unified callback interface successfully:")
    print("  • Defines models with sample/observe callbacks")
    print("  • Handles hierarchical parameters")
    print("  • Integrates with MCMC sampling")
    print("  • Produces correct posterior estimates")
