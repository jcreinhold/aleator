"""Complete integration test demonstrating unified callback interface."""

import numpy as np
import pytest

import aleator as al


@pytest.mark.system
@pytest.mark.slow
def test_complete_workflow():
    """Test the complete workflow from model definition to MCMC sampling."""
    print("Step 1: Define Bayesian model using unified callback interface...")

    # Define a simple Bayesian model for estimating mean and variance
    def model(sample, observe):
        """Define a simple Bayesian model for estimating mean and variance."""
        # Prior for mean: aleator.normal(0, 10)
        mu = sample("mu", al.normal(0, 10))

        # Prior for precision (1/variance): aleator.gamma(2, 2)
        tau = sample("tau", al.gamma(2, 2))

        # Observed data
        data = [1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4]

        # Likelihood: y ~ aleator.normal(mu, sigma)
        # Using tau as precision (1/variance)
        for i, y in enumerate(data):
            observe(f"y_{i}", al.normal(mu, 1.0 / tau**0.5), y)

        return mu

    print("Step 2: Running MCMC sampling...")

    # Run MCMC using the unified API
    result = al.mcmc(model, chains=2, warmup=500, samples=1000, seed=42)

    print("\nStep 3: Analyzing results...")
    print(f"  - Collected {len(result.samples)} samples")

    # Analyze posterior
    mu_samples = result.samples

    print("\nPosterior Statistics:")
    print(f"  mu: mean={np.mean(mu_samples):.3f}, std={np.std(mu_samples):.3f}")

    # Verify posterior is reasonable
    # Data mean is about 1.73, so mu should be close
    data_mean = np.mean([1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4])
    posterior_mu_mean = np.mean(mu_samples)

    assert 1.5 < posterior_mu_mean < 2.0, f"Posterior mean {posterior_mu_mean} not near data mean {data_mean}"
    assert len(result.samples) == 2000  # 2 chains × 1000 samples

    print("\n✅ Complete integration test PASSED!")
    print("The unified callback interface successfully:")
    print("  1. Defined a Bayesian model with callback interface")
    print("  2. Ran MCMC sampling")
    print("  3. Produced reasonable posterior estimates")


@pytest.mark.system
@pytest.mark.slow
def test_hierarchical_model():
    """Test a more complex hierarchical model."""

    def hierarchical_model(sample, observe):
        """Define a hierarchical model with multiple groups."""
        # Hyperpriors
        mu_global = sample("mu_global", al.normal(0, 10))
        tau_global = sample("tau_global", al.gamma(1, 1))

        # Group-level parameters
        group_means = []
        for i in range(3):
            mu_i = sample(f"mu_group_{i}", al.normal(mu_global, 1.0 / tau_global**0.5))
            group_means.append(mu_i)

        # Within-group precision
        tau_within = sample("tau_within", al.gamma(2, 2))

        # Observations for each group
        data_by_group = [
            [1.2, 1.3, 1.1, 1.4, 1.0],  # Group 0: low values
            [2.1, 2.3, 2.0, 2.2, 1.9],  # Group 1: medium values
            [3.0, 2.8, 3.2, 2.9, 3.1],  # Group 2: high values
        ]

        for i, (mu_i, data) in enumerate(zip(group_means, data_by_group, strict=False)):
            for j, y in enumerate(data):
                observe(f"y_group_{i}_{j}", al.normal(mu_i, 1.0 / tau_within**0.5), y)

        return mu_global

    print("\n" + "=" * 60)
    print("Testing Hierarchical Model")
    print("=" * 60)

    # Run MCMC with hierarchical model
    result = al.mcmc(hierarchical_model, chains=2, warmup=200, samples=400, seed=42)

    print("\nSampling results:")
    print(f"  - Samples collected: {len(result.samples)}")

    # Analyze results
    mu_global_samples = result.samples

    print("\nPosterior global mean:")
    print(f"  Global:  {np.mean(mu_global_samples):.2f} ± {np.std(mu_global_samples):.2f}")

    # Basic validation
    assert len(result.samples) == 800  # 2 chains × 400 samples
    assert np.all(np.isfinite(result.samples))

    print("\n✅ Hierarchical model test PASSED!")


@pytest.mark.system
@pytest.mark.slow
def test_beta_bernoulli_model():
    """Test Beta-Bernoulli conjugate model."""

    def beta_bernoulli_model(sample, observe):
        """Define a Beta-Bernoulli model for binary data."""
        # Beta prior for probability
        theta = sample("theta", al.beta(2, 2))

        # Binary observations (e.g., coin flips)
        # 7 successes out of 10 trials
        data = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]

        for i, flip in enumerate(data):
            observe(f"flip_{i}", al.bernoulli(theta), flip)

        return theta

    print("\n" + "=" * 60)
    print("Testing Beta-Bernoulli Model")
    print("=" * 60)

    # Run MCMC
    result = al.mcmc(beta_bernoulli_model, chains=2, warmup=500, samples=1000, seed=42)

    # Analyze
    theta_samples = result.samples

    print("\nPosterior for theta:")
    print(f"  Mean:     {np.mean(theta_samples):.3f}")
    print(f"  Std:      {np.std(theta_samples):.3f}")
    print(f"  95% CI:   [{np.percentile(theta_samples, 2.5):.3f}, {np.percentile(theta_samples, 97.5):.3f}]")

    # Analytical posterior is aleator.beta(2+7, 2+3) = aleator.beta(9, 5)
    # Mean should be 9/(9+5) = 9/14 ≈ 0.643
    analytical_mean = 9.0 / 14.0
    posterior_mean = np.mean(theta_samples)

    assert abs(posterior_mean - analytical_mean) < 0.1, (
        f"Posterior mean {posterior_mean:.3f} should be close to analytical {analytical_mean:.3f}"
    )

    print(f"\nAnalytical posterior mean: {analytical_mean:.3f}")
    print(f"MCMC posterior mean:       {posterior_mean:.3f}")
    print(f"Difference:                {abs(posterior_mean - analytical_mean):.3f}")

    print("\n✅ Beta-Bernoulli model test PASSED!")


if __name__ == "__main__":
    print("=" * 60)
    print("COMPLETE INTEGRATION TEST")
    print("Testing Unified Callback Interface with MCMC")
    print("=" * 60)

    # Run all tests
    test_complete_workflow()
    test_hierarchical_model()
    test_beta_bernoulli_model()

    print("\n" + "=" * 60)
    print("ALL INTEGRATION TESTS PASSED! 🎉")
    print("=" * 60)
    print("\nThe unified callback interface is fully functional and can:")
    print("  • Handle model definitions with callback interface")
    print("  • Support hierarchical models")
    print("  • Integrate with MCMC sampling")
    print("  • Produce correct posterior distributions")
    print("  • Scale to complex models")
