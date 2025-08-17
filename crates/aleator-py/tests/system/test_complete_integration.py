"""Complete integration test demonstrating the lazy distribution system with NUTS."""

import json

import numpy as np
import pytest

import aleator as al
from aleator.lazy_distributions import Bernoulli, Beta, Gamma, Normal
from aleator.recording_context import RecordingContext


@pytest.mark.system
@pytest.mark.slow
def test_complete_workflow():
    """Test the complete workflow from model definition to NUTS sampling."""

    # Step 1: Define a Bayesian model using lazy distributions
    def define_model():
        """Define a simple Bayesian model for estimating mean and variance."""
        ctx = RecordingContext()

        # Prior for mean: Normal(0, 10)
        mu = ctx.sample("mu", Normal(0, 10))

        # Prior for precision (1/variance): Gamma(2, 2)
        tau = ctx.sample("tau", Gamma(2, 2))

        # Transform precision to standard deviation
        # sigma = 1 / sqrt(tau)
        # For simplicity, we'll use tau directly as 1/sigma^2
        # So sigma = 1/sqrt(tau) = tau^(-0.5)
        sigma = tau ** (-0.5)

        # Observed data
        data = [1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4]

        # Likelihood: y ~ Normal(mu, sigma)
        ctx.observe("y", Normal(mu, sigma), data)

        return ctx

    # Step 2: Record the model structure
    print("Step 1: Recording model structure...")
    recording_ctx = define_model()

    # Verify model was recorded correctly
    assert recording_ctx.param_count == 2  # mu and tau
    assert recording_ctx.param_names == ["mu", "tau"]
    assert len(recording_ctx.operations) == 12  # 2 samples + 10 observations

    print(f"  - Recorded {recording_ctx.param_count} parameters")
    print(f"  - Recorded {len(recording_ctx.operations)} operations")

    # Step 3: Convert to JSON for Rust
    print("\nStep 2: Converting to JSON specification...")
    json_spec = recording_ctx.to_json()
    spec_data = json.loads(json_spec)

    # Verify JSON structure
    assert spec_data["num_params"] == 2
    assert len(spec_data["operations"]) == 12

    # Check that symbolic operations were preserved
    tau_sample = spec_data["operations"][1]
    assert tau_sample["type"] == "sample"
    assert tau_sample["name"] == "tau"
    assert tau_sample["distribution"]["type"] == "Gamma"

    # Check that the transformation tau^(-0.5) is encoded in observations
    first_obs = spec_data["operations"][2]
    assert first_obs["type"] == "observe"
    assert first_obs["distribution"]["type"] == "Normal"
    # The sigma parameter should be a symbolic operation
    sigma_spec = first_obs["distribution"]["sigma"]
    assert sigma_spec["type"] == "op"
    assert sigma_spec["op"] == "pow"

    print("  - JSON specification validated")

    # Step 4: Create LazyProgram from JSON
    print("\nStep 3: Creating LazyProgram from JSON...")
    lazy_program = al.LazyProgram.from_json(json_spec)

    assert lazy_program.num_params == 2
    print(f"  - Created LazyProgram with {lazy_program.num_params} parameters")

    # Step 5: Create NUTS sampler
    print("\nStep 4: Creating NUTS sampler...")

    # Create configuration
    config = al.NUTSConfig(target_accept_prob=0.8, max_tree_depth=10, diagonal_mass=True)

    nuts = al.NUTS.from_lazy_program(lazy_program, config=config)
    assert nuts.num_params == 2
    print(f"  - Created NUTS sampler for {nuts.num_params} parameters")

    # Step 6: Run NUTS sampling
    print("\nStep 5: Running NUTS sampling...")
    print("  - Warmup: 500 iterations")
    print("  - Samples: 1000 iterations")

    # Initial values close to reasonable values
    initial = [1.5, 4.0]  # mu near data mean, tau = 4 => sigma = 0.5

    results = nuts.sample(warmup=500, samples=1000, initial=initial)

    print("\nStep 6: Analyzing results...")
    print(f"  - Collected {len(results.samples)} samples")
    print(f"  - Divergent transitions: {results.num_divergent}")
    print(f"  - Mean acceptance probability: {results.mean_accept_prob:.3f}")
    print(f"  - Mean tree depth: {results.mean_tree_depth:.2f}")

    # Step 7: Analyze posterior
    samples_array = np.array(results.samples)
    mu_samples = samples_array[:, 0]
    tau_samples = samples_array[:, 1]
    sigma_samples = 1.0 / np.sqrt(tau_samples)

    print("\nPosterior Statistics:")
    print(f"  mu:    mean={np.mean(mu_samples):.3f}, std={np.std(mu_samples):.3f}")
    print(f"  sigma: mean={np.mean(sigma_samples):.3f}, std={np.std(sigma_samples):.3f}")

    # Verify posterior is reasonable
    # Data mean is about 1.73, so mu should be close
    data_mean = np.mean([1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4])
    posterior_mu_mean = np.mean(mu_samples)

    assert 1.5 < posterior_mu_mean < 2.0, f"Posterior mean {posterior_mu_mean} not near data mean {data_mean}"
    assert np.mean(sigma_samples) > 0, "Sigma should be positive"

    # Check convergence diagnostics
    assert results.num_divergent < 50, f"Too many divergent transitions: {results.num_divergent}"
    assert 0.6 < results.mean_accept_prob < 0.95, f"Acceptance rate {results.mean_accept_prob} outside good range"

    print("\n✅ Complete integration test PASSED!")
    print("The lazy distribution system successfully:")
    print("  1. Recorded a Bayesian model with symbolic parameters")
    print("  2. Handled dependent distributions (sigma = tau^(-0.5))")
    print("  3. Serialized to JSON for Rust processing")
    print("  4. Created a LazyProgram that works with autodiff")
    print("  5. Ran NUTS sampling with good convergence")
    print("  6. Produced reasonable posterior estimates")


@pytest.mark.system
@pytest.mark.slow
def test_hierarchical_model():
    """Test a more complex hierarchical model."""

    def define_hierarchical_model():
        """Define a hierarchical model with multiple groups."""
        ctx = RecordingContext()

        # Hyperpriors
        mu_global = ctx.sample("mu_global", Normal(0, 10))
        tau_global = ctx.sample("tau_global", Gamma(1, 1))
        sigma_global = tau_global ** (-0.5)

        # Group-level parameters
        group_means = []
        for i in range(3):
            mu_i = ctx.sample(f"mu_group_{i}", Normal(mu_global, sigma_global))
            group_means.append(mu_i)

        # Within-group precision
        tau_within = ctx.sample("tau_within", Gamma(2, 2))
        sigma_within = tau_within ** (-0.5)

        # Observations for each group
        data_by_group = [
            [1.2, 1.3, 1.1, 1.4, 1.0],  # Group 0: low values
            [2.1, 2.3, 2.0, 2.2, 1.9],  # Group 1: medium values
            [3.0, 2.8, 3.2, 2.9, 3.1],  # Group 2: high values
        ]

        for i, (mu_i, data) in enumerate(zip(group_means, data_by_group, strict=False)):
            ctx.observe(f"y_group_{i}", Normal(mu_i, sigma_within), data)

        return ctx

    print("\n" + "=" * 60)
    print("Testing Hierarchical Model")
    print("=" * 60)

    # Record model
    recording_ctx = define_hierarchical_model()

    print("Model structure:")
    print(f"  - Parameters: {recording_ctx.param_count}")
    print(f"  - Parameter names: {recording_ctx.param_names}")
    print(f"  - Operations: {len(recording_ctx.operations)}")

    # Convert to LazyProgram
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    # Create NUTS sampler
    nuts = al.NUTS.from_lazy_program(lazy_program)

    # Run sampling with fewer iterations for testing
    results = nuts.sample(
        warmup=200,
        samples=400,
        initial=None,  # Use default initialization
    )

    print("\nSampling results:")
    print(f"  - Samples collected: {len(results.samples)}")
    print(f"  - Divergent transitions: {results.num_divergent}")
    print(f"  - Mean acceptance: {results.mean_accept_prob:.3f}")

    # Analyze group means
    samples_array = np.array(results.samples)

    mu_global_samples = samples_array[:, 0]
    mu_group_0_samples = samples_array[:, 2]
    mu_group_1_samples = samples_array[:, 3]
    mu_group_2_samples = samples_array[:, 4]

    print("\nPosterior group means:")
    print(f"  Global:  {np.mean(mu_global_samples):.2f} ± {np.std(mu_global_samples):.2f}")
    print(f"  Group 0: {np.mean(mu_group_0_samples):.2f} ± {np.std(mu_group_0_samples):.2f}")
    print(f"  Group 1: {np.mean(mu_group_1_samples):.2f} ± {np.std(mu_group_1_samples):.2f}")
    print(f"  Group 2: {np.mean(mu_group_2_samples):.2f} ± {np.std(mu_group_2_samples):.2f}")

    # Verify the model learned the group structure
    assert np.mean(mu_group_0_samples) < np.mean(mu_group_1_samples) < np.mean(mu_group_2_samples), (
        "Model should learn group ordering"
    )

    print("\n✅ Hierarchical model test PASSED!")


@pytest.mark.system
@pytest.mark.slow
def test_beta_bernoulli_model():
    """Test Beta-Bernoulli conjugate model."""

    def define_beta_bernoulli():
        """Define a Beta-Bernoulli model for binary data."""
        ctx = RecordingContext()

        # Beta prior for probability
        theta = ctx.sample("theta", Beta(2, 2))

        # Binary observations (e.g., coin flips)
        # 7 successes out of 10 trials
        data = [1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]

        ctx.observe("flips", Bernoulli(theta), data)

        return ctx

    print("\n" + "=" * 60)
    print("Testing Beta-Bernoulli Model")
    print("=" * 60)

    # Record and convert
    recording_ctx = define_beta_bernoulli()
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    # Sample
    nuts = al.NUTS.from_lazy_program(lazy_program)
    results = nuts.sample(warmup=500, samples=1000)

    # Analyze
    theta_samples = np.array([s[0] for s in results.samples])

    print("\nPosterior for theta:")
    print(f"  Mean:     {np.mean(theta_samples):.3f}")
    print(f"  Std:      {np.std(theta_samples):.3f}")
    print(f"  95% CI:   [{np.percentile(theta_samples, 2.5):.3f}, {np.percentile(theta_samples, 97.5):.3f}]")

    # Analytical posterior is Beta(2+7, 2+3) = Beta(9, 5)
    # Mean should be 9/(9+5) = 9/14 ≈ 0.643
    analytical_mean = 9.0 / 14.0
    posterior_mean = np.mean(theta_samples)

    assert abs(posterior_mean - analytical_mean) < 0.05, (
        f"Posterior mean {posterior_mean:.3f} should be close to analytical {analytical_mean:.3f}"
    )

    print(f"\nAnalytical posterior mean: {analytical_mean:.3f}")
    print(f"NUTS posterior mean:       {posterior_mean:.3f}")
    print(f"Difference:                {abs(posterior_mean - analytical_mean):.3f}")

    print("\n✅ Beta-Bernoulli model test PASSED!")


if __name__ == "__main__":
    print("=" * 60)
    print("COMPLETE INTEGRATION TEST")
    print("Testing Lazy Distribution System with NUTS")
    print("=" * 60)

    # Run all tests
    test_complete_workflow()
    test_hierarchical_model()
    test_beta_bernoulli_model()

    print("\n" + "=" * 60)
    print("ALL INTEGRATION TESTS PASSED! 🎉")
    print("=" * 60)
    print("\nThe lazy distribution system is fully functional and can:")
    print("  • Handle symbolic parameters and operations")
    print("  • Support dependent distributions")
    print("  • Serialize models to JSON")
    print("  • Integrate with NUTS sampling")
    print("  • Produce correct posterior distributions")
    print("  • Scale to hierarchical models")
