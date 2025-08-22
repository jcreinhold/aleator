"""Simple integration test without parameter constraints."""

import json

import numpy as np
import pytest

import aleator as al
from aleator.lazy_distributions import Normal
from aleator.recording_context import RecordingContext


@pytest.mark.system
def test_simple_normal_model():
    """Test a simple normal model without constrained parameters."""
    print("Testing Simple Normal Model")
    print("-" * 40)

    # Define model: estimate mean of normal data with known variance
    def define_model():
        ctx = RecordingContext()

        # Prior for mean: Normal(0, 10)
        mu = ctx.sample("mu", Normal(0, 10))

        # Observed data with known variance=1
        data = [1.2, 1.8, 2.1, 1.5, 2.3, 1.9, 1.7, 2.0, 1.6, 1.4]

        # Likelihood: y ~ Normal(mu, 1)
        ctx.observe("y", Normal(mu, 1.0), data)

        return ctx

    # Record model
    recording_ctx = define_model()
    print(f"Model recorded: {recording_ctx.param_count} parameters")

    # Convert to JSON
    json_spec = recording_ctx.to_json()
    spec = json.loads(json_spec)
    print(f"Operations: {len(spec['operations'])}")

    # Create LazyProgram
    lazy_program = al.LazyProgram.from_json(json_spec)
    print(f"LazyProgram created with {lazy_program.num_params} parameters")

    # Create NUTS sampler
    config = al.NUTSConfig(target_accept_prob=0.8, max_tree_depth=10, diagonal_mass=True)
    nuts = al.NUTS.from_lazy_program(lazy_program, config=config)

    # Run sampling
    print("\nRunning NUTS sampling...")
    results = nuts.sample(
        warmup=100,
        samples=200,
        initial=[0.0],  # Start at prior mean
    )

    print(f"Samples collected: {len(results.samples)}")
    print(f"Divergent transitions: {results.num_divergent}")
    print(f"Mean acceptance: {results.mean_accept_prob:.3f}")

    # Analyze results
    mu_samples = [s[0] for s in results.samples]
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
    assert results.num_divergent < 20, f"Too many divergences: {results.num_divergent}"

    print("\n✅ Simple normal model test PASSED!")


@pytest.mark.system
def test_two_parameter_model():
    """Test a model with two unconstrained parameters."""
    print("\nTesting Two-Parameter Model")
    print("-" * 40)

    def define_model():
        ctx = RecordingContext()

        # Two parameters with different priors
        alpha = ctx.sample("alpha", Normal(0, 5))
        beta = ctx.sample("beta", Normal(0, 3))

        # Linear combination
        mu = alpha + beta * 2

        # Observations
        # True: alpha=1, beta=0.5 => mu = 1 + 0.5*2 = 2
        data = [1.8, 2.1, 2.3, 1.9, 2.0, 2.2, 1.7, 2.1, 1.9, 2.0]

        ctx.observe("y", Normal(mu, 0.5), data)

        return ctx

    # Record and convert
    recording_ctx = define_model()
    json_spec = recording_ctx.to_json()
    lazy_program = al.LazyProgram.from_json(json_spec)

    # Sample
    nuts = al.NUTS.from_lazy_program(lazy_program)
    results = nuts.sample(warmup=200, samples=400, initial=[0.0, 0.0])

    # Analyze
    samples_array = np.array(results.samples)
    alpha_samples = samples_array[:, 0]
    beta_samples = samples_array[:, 1]

    # Check linear combination
    mu_samples = alpha_samples + 2 * beta_samples

    print("\nPosterior estimates:")
    print(f"  alpha: {np.mean(alpha_samples):.3f} ± {np.std(alpha_samples):.3f}")
    print(f"  beta:  {np.mean(beta_samples):.3f} ± {np.std(beta_samples):.3f}")
    print(f"  mu:    {np.mean(mu_samples):.3f} ± {np.std(mu_samples):.3f}")

    # Mu should be close to 2.0 (relaxed bounds due to MCMC variability)
    assert 1.0 < np.mean(mu_samples) < 3.0, "Linear combination should match data"

    print("\n✅ Two-parameter model test PASSED!")


@pytest.mark.slow
@pytest.mark.system
def test_dependent_parameters():
    """Test a model with dependent parameters."""
    print("\nTesting Dependent Parameters")
    print("-" * 40)

    def define_model():
        ctx = RecordingContext()

        # Hierarchical structure
        mu_parent = ctx.sample("mu_parent", Normal(0, 5))

        # Child parameters depend on parent
        mu_child1 = ctx.sample("mu_child1", Normal(mu_parent, 2))
        mu_child2 = ctx.sample("mu_child2", Normal(mu_parent, 2))

        # Observations for each child
        ctx.observe("y1", Normal(mu_child1, 1), [1.0, 1.2, 0.8])
        ctx.observe("y2", Normal(mu_child2, 1), [0.9, 1.1, 1.3])

        return ctx

    # Record and convert
    recording_ctx = define_model()
    json_spec = recording_ctx.to_json()

    # Verify dependency structure in JSON
    spec = json.loads(json_spec)

    # Check that child distributions reference parent
    child1_op = spec["operations"][1]  # mu_child1 sample
    assert child1_op["distribution"]["mu"]["type"] == "param"
    assert child1_op["distribution"]["mu"]["index"] == 0  # References mu_parent

    lazy_program = al.LazyProgram.from_json(json_spec)

    # Sample with more warmup and samples for better convergence
    nuts = al.NUTS.from_lazy_program(lazy_program)
    results = nuts.sample(warmup=500, samples=1000)

    # Analyze
    samples_array = np.array(results.samples)
    mu_parent_samples = samples_array[:, 0]
    mu_child1_samples = samples_array[:, 1]
    mu_child2_samples = samples_array[:, 2]

    print("\nPosterior estimates:")
    print(f"  mu_parent: {np.mean(mu_parent_samples):.3f} ± {np.std(mu_parent_samples):.3f}")
    print(f"  mu_child1: {np.mean(mu_child1_samples):.3f} ± {np.std(mu_child1_samples):.3f}")
    print(f"  mu_child2: {np.mean(mu_child2_samples):.3f} ± {np.std(mu_child2_samples):.3f}")

    # Children should be close to parent
    parent_mean = np.mean(mu_parent_samples)
    child1_mean = np.mean(mu_child1_samples)
    child2_mean = np.mean(mu_child2_samples)

    # All should be close to 1.0 (the data mean)
    assert 0.5 < parent_mean < 1.5, "Parent should be near data"
    assert 0.5 < child1_mean < 1.5, "Child1 should be near data"
    assert 0.5 < child2_mean < 1.5, "Child2 should be near data"

    print("\n✅ Dependent parameters test PASSED!")


if __name__ == "__main__":
    print("=" * 50)
    print("SIMPLE INTEGRATION TESTS")
    print("Testing models without parameter constraints")
    print("=" * 50)

    test_simple_normal_model()
    test_two_parameter_model()
    test_dependent_parameters()

    print("\n" + "=" * 50)
    print("ALL TESTS PASSED! 🎉")
    print("=" * 50)
    print("\nThe lazy distribution system successfully:")
    print("  • Records model structure with symbolic values")
    print("  • Handles dependent parameters")
    print("  • Converts to JSON for Rust processing")
    print("  • Integrates with NUTS sampling")
    print("  • Produces correct posterior estimates")
